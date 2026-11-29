"""Account-bound sealed worker repository; the SQLite image never reaches disk in clear.

Reuse the W1-W3 transitions inside a per-account cross-process lock. Each successful
transaction replaces one authenticated snapshot. No production memory is opened.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from .remote_accounts import _seal, _unseal
from .worker_orchestrator import Orchestrator, Refused, SCHEMA, _token
from . import worker_policies as policies
from . import worker_learning as learning

FILE = "workers.sealed"
MAGIC = b"WKR1"
MAX_BYTES = 16 * 1024 * 1024
MAX_WORKERS = 128
MAX_JOBS = 1000
MAX_HISTORY = 10000
TABLES = {
    "feedback": learning.FIELDS,
    "policies": policies.FIELDS,
    "workers": ("account", "id", "capabilities", "projects", "enabled", "last_seen"),
    "jobs": ("account", "id", "request_key", "spec", "state", "created", "changed", "worker",
             "fence", "lease_until", "deadline", "result"),
    "history": ("seq", "account", "job", "state", "at", "actor", "reason"),
}


@contextmanager
def locked(path):
    """Advisory OS lock, shared across processes. Never unlink the lock file."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if os.name == "nt":
            import msvcrt
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class SealedOrchestrator(Orchestrator):
    def __init__(self, folder, key, account, clock=time.time):
        self.account, self.key, self.clock = _token(account), key, clock
        self.path = Path(folder) / FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.label = "workers:v1:" + self.account

    def _identity(self):
        """Which snapshot file is on disk now: None if there is none."""
        try:
            found = self.path.stat()
        except FileNotFoundError:
            return None
        return found.st_ino, found.st_size, found.st_mtime_ns

    def _restore(self, db):
        # Under the lock no other writer is between mkstemp and rename, so a temporary
        # snapshot left here is from a writer that crashed: remove it (P4).
        for orphan in self.path.parent.glob(".workers-*"):
            orphan.unlink(missing_ok=True)
        self._seen = self._identity()
        if self._seen is None:
            return
        if self.path.stat().st_size > MAX_BYTES + 64:
            raise ValueError("worker snapshot exceeds limit")
        blob = self.path.read_bytes()
        plain = _unseal(self.key, blob[len(MAGIC):], self.label) if blob.startswith(MAGIC) else None
        if plain is None:
            raise ValueError("worker snapshot authentication failed")
        data = json.loads(plain)
        if (not isinstance(data, dict) or set(data) not in (
                set(TABLES), set(TABLES) - {"feedback"}, set(TABLES) - {"feedback", "policies"})):
            raise ValueError("invalid worker snapshot")
        for table, columns in TABLES.items():
            rows = data.get(table, [])
            if any(not isinstance(row, list) or len(row) != len(columns)
                   or row[columns.index("account")] != self.account for row in rows):
                raise ValueError("invalid worker snapshot account")
            db.executemany("INSERT INTO " + table + "(" + ",".join(columns) + ") VALUES("
                           + ",".join("?" for _ in columns) + ")", rows)

    def _save(self, db):
        data = {}
        for table, columns in TABLES.items():
            rows = [list(row) for row in db.execute("SELECT " + ",".join(columns) + " FROM " + table)]
            if any(row[columns.index("account")] != self.account for row in rows):
                raise Refused("account boundary")
            data[table] = rows
        # Fail closed rather than erase old idempotency keys/history. At most
        # 1000 jobs with bounded specs and a finite transition graph leave ample
        # room for terminal transitions within the history and byte limits.
        if (len(data["workers"]) > MAX_WORKERS or len(data["jobs"]) > MAX_JOBS
                or len(data["history"]) > MAX_HISTORY):
            raise Refused("worker repository capacity")
        plain = json.dumps(data, separators=(",", ":")).encode()
        if len(plain) > MAX_BYTES:
            raise Refused("worker repository capacity")
        blob = MAGIC + _seal(self.key, plain, self.label)
        # Every writer holds the lock, so the snapshot (and the lock file) can only have
        # changed or gone during this transaction if the account was deleted or restored
        # meanwhile. Then write nothing rather than bring a deleted repository back (P4).
        if self._identity() != getattr(self, "_seen", None) or not self.path.with_suffix(".lock").exists():
            raise OSError("worker repository changed during the transaction")
        fd, name = tempfile.mkstemp(prefix=".workers-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(blob)
                out.flush()
                os.fsync(out.fileno())
            os.replace(name, self.path)
            self._seen = self._identity()
            if os.name != "nt":
                dirfd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(dirfd)
                finally:
                    os.close(dirfd)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    @contextmanager
    def _tx(self):
        with locked(self.path.with_suffix(".lock")):
            db = sqlite3.connect(":memory:", isolation_level=None)
            db.row_factory = sqlite3.Row
            try:
                db.execute("PRAGMA temp_store=MEMORY")
                db.executescript(SCHEMA)
                self._restore(db)
                baseline = db.total_changes
                db.execute("BEGIN IMMEDIATE")
                yield db
                db.commit()
                if db.total_changes != baseline:
                    self._save(db)
            except BaseException:
                db.rollback()
                raise
            finally:
                db.close()

    def overview(self):
        with self._tx() as db:
            self._expire(db, self.account, self._now())
            policies.sweep(self, db, self.account, self._now())
            workers = []
            for row in db.execute("SELECT * FROM workers WHERE account=? ORDER BY id", (self.account,)):
                worker = dict(row)
                worker["capabilities"] = json.loads(worker["capabilities"])
                worker["projects"] = json.loads(worker["projects"])
                worker["enabled"] = bool(worker["enabled"])
                workers.append(worker)
            jobs = [self._public(dict(row)) for row in db.execute(
                "SELECT * FROM jobs WHERE account=? ORDER BY created DESC,id", (self.account,))]
            return {"workers": workers, "jobs": jobs,
                    "feedback": [dict(row) for row in db.execute("SELECT * FROM feedback WHERE account=? ORDER BY at,job", (self.account,))],
                    "policies": [policies.public(row) for row in db.execute(
                        "SELECT * FROM policies WHERE account=? ORDER BY created,id", (self.account,))]}
