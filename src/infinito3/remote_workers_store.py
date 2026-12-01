"""Account-bound sealed worker repository; the SQLite image never reaches disk in clear.

Reuse the W1-W3 transitions inside a per-account cross-process lock. Each successful
transaction replaces one authenticated snapshot. No production memory is opened.

P2: before each operation the repository first applies, and saves on its own, the
quarantine a restore asked for (remote_backup.restore leaves RESTORED next to the
snapshot) and the daily retention of old finished jobs. Both are recorded in the
history under the pseudo-job MAINTENANCE and shown in overview().
"""
from contextlib import contextmanager
import hashlib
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
# Finished jobs (and their history, feedback and idempotency keys) are kept this long after
# their last change. Proposed value; the owner decides (docs/INFINITO_WORKER_AUTH_W4_2026-11-29.md).
# Longer than the 90-day learning window (worker_learning.WINDOW_SECONDS), so no evidence is lost.
RETENTION_DAYS = 120
DAY = 86400
TERMINAL = ("succeeded", "failed", "cancelled")
RESTORED = "workers.restored"
MAINTENANCE = "maintenance"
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

    def _quarantine(self, db, now, restore_id):
        """After a restore nothing in the copy may run again: the copy may predate claims,
        reports and approvals made later. Every worker is revoked (enrol again), every active
        policy revoked, and every unfinished job becomes uncertain, which only the owner closes."""
        reason = "restored:" + restore_id
        if db.execute("SELECT 1 FROM history WHERE account=? AND job=? AND reason=?",
                      (self.account, MAINTENANCE, reason)).fetchone():
            return  # this restore was already applied; the marker outlived the save
        db.execute("UPDATE workers SET enabled=0 WHERE account=?", (self.account,))
        db.execute("UPDATE policies SET state='revoked' WHERE account=? AND state='active'", (self.account,))
        for row in db.execute("SELECT * FROM jobs WHERE account=? AND state NOT IN (?,?,?)",
                              (self.account,) + TERMINAL).fetchall():
            self._move(db, row, "uncertain", now, "system", "restored_from_backup")
        self._event(db, self.account, MAINTENANCE, "quarantined", now, "system", reason)

    def _retain(self, db, now):
        """Prune finished jobs last changed before the cutoff, with their history and feedback.
        The cutoff moves once per UTC day, so this prunes at most once a day. Never pruned: work
        that is not finished (proposed, queued, running, review, uncertain: the owner still has to
        act), a dependency of a job that stays, the parent of any policy, and the jobs of an
        active policy (their auto: idempotency keys stop that policy from repeating them)."""
        cutoff = (now // DAY - RETENTION_DAYS) * DAY
        account = self.account
        old = {row["id"] for row in db.execute(
            "SELECT id FROM jobs WHERE account=? AND state IN (?,?,?) AND changed<?",
            (account,) + TERMINAL + (cutoff,))}
        stale_log = db.execute("SELECT count(*) FROM history WHERE account=? AND job=? AND at<?",
                               (account, MAINTENANCE, cutoff)).fetchone()[0]
        if not old and not stale_log:
            return
        specs = {row["id"]: json.loads(row["spec"]) for row in db.execute(
            "SELECT id,spec FROM jobs WHERE account=?", (account,))}
        rules = db.execute("SELECT id,spec,state FROM policies WHERE account=?", (account,)).fetchall()
        active = {rule["id"] for rule in rules if rule["state"] == "active"}
        prune = old - {json.loads(rule["spec"])["parent"] for rule in rules}
        prune -= {job for job in prune if specs[job].get("policy_id") in active}
        changed = True
        while changed:  # a job that stays keeps its dependencies, and theirs
            changed = False
            for job, spec in specs.items():
                if job not in prune:
                    needed = prune.intersection(spec["dependencies"])
                    if needed:
                        prune -= needed
                        changed = True
        counts = [0, 0, 0]
        for job in sorted(prune):
            counts[0] += db.execute("DELETE FROM jobs WHERE account=? AND id=?", (account, job)).rowcount
            counts[1] += db.execute("DELETE FROM history WHERE account=? AND job=?", (account, job)).rowcount
            counts[2] += db.execute("DELETE FROM feedback WHERE account=? AND job=?", (account, job)).rowcount
        db.execute("DELETE FROM history WHERE account=? AND job=? AND at<?", (account, MAINTENANCE, cutoff))
        if prune:
            self._event(db, account, MAINTENANCE, "retained", now, "system",
                        "pruned jobs=%d history=%d feedback=%d before=%d" % (*counts, cutoff))

    def _maintain(self, db):
        """Quarantine after a restore, then retention: committed and saved before the operation,
        so they stay even if the operation is then refused."""
        marker = self.path.parent / RESTORED
        restore_id = hashlib.sha256(marker.read_bytes()).hexdigest()[:32] if marker.exists() else None
        before = db.total_changes
        now = self._now()
        db.execute("BEGIN IMMEDIATE")
        try:
            if restore_id:
                self._quarantine(db, now, restore_id)
            self._retain(db, now)
            db.commit()
        except BaseException:
            db.rollback()
            raise
        if db.total_changes != before:
            self._save(db)
        if restore_id:
            # Only once the quarantined snapshot is on disk. A crash in between applies it
            # again, which the restore id recorded in the history makes a no-op.
            marker.unlink(missing_ok=True)

    @contextmanager
    def _tx(self):
        with locked(self.path.with_suffix(".lock")):
            db = sqlite3.connect(":memory:", isolation_level=None)
            db.row_factory = sqlite3.Row
            try:
                db.execute("PRAGMA temp_store=MEMORY")
                db.executescript(SCHEMA)
                self._restore(db)
                self._maintain(db)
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
            maintenance = [dict(row) for row in db.execute(
                "SELECT state,at,reason FROM history WHERE account=? AND job=? ORDER BY seq DESC LIMIT 20",
                (self.account, MAINTENANCE))]
            return {"workers": workers, "jobs": jobs, "maintenance": maintenance,
                    "retention_days": RETENTION_DAYS,
                    "feedback": [dict(row) for row in db.execute("SELECT * FROM feedback WHERE account=? ORDER BY at,job", (self.account,))],
                    "policies": [policies.public(row) for row in db.execute(
                        "SELECT * FROM policies WHERE account=? ORDER BY created,id", (self.account,))]}
