"""W1-W3 worker orchestration prototype: deterministic, durable, no execution.

This SQLite repository is for synthetic/local integration tests. It does not authenticate
callers, encrypt contents, call agents, schedule itself, or expose an HTTP/MCP endpoint.
All account, owner and worker identities must be supplied by a trusted future adapter.
Never open a production database with this prototype.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import worker_policies as policies
from . import worker_learning as learning

# Structured capabilities, NOT shell commands. A future adapter maps these to a
# reviewed operation inside an explicitly allowed project/worktree.
CAPABILITIES = frozenset({"code.prepare", "code.review", "code.test", "research.report", "device.check_in", policies.CAPABILITY})
TRIGGERS = frozenset({"direct", "schedule", "after", "supervisor"})
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,119}")
MAX_LEASE = 120
MAX_RUNTIME = 4 * 60 * 60
MAX_DEPENDENCIES = 20
MAX_OPEN = 300


class Refused(ValueError):
    """The transition or identifier is invalid."""


def _token(value):
    if not isinstance(value, str) or not TOKEN.fullmatch(value):
        raise Refused("invalid identifier")
    return value


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise Refused("invalid integer")
    return value


def _names(values, *, limit=20):
    if not isinstance(values, (list, tuple, set, frozenset)) or not 1 <= len(values) <= limit:
        raise Refused("invalid list of identifiers")
    return sorted({_token(v) for v in values})


def _dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


SCHEMA = """
CREATE TABLE IF NOT EXISTS workers (
    account TEXT NOT NULL, id TEXT NOT NULL, capabilities TEXT NOT NULL,
    projects TEXT NOT NULL, enabled INTEGER NOT NULL, last_seen INTEGER,
    PRIMARY KEY(account,id)
);
CREATE TABLE IF NOT EXISTS jobs (
    account TEXT NOT NULL, id TEXT NOT NULL, request_key TEXT NOT NULL,
    spec TEXT NOT NULL, state TEXT NOT NULL, created INTEGER NOT NULL,
    changed INTEGER NOT NULL, worker TEXT, fence INTEGER NOT NULL DEFAULT 0,
    lease_until INTEGER, deadline INTEGER, result TEXT,
    PRIMARY KEY(account,id), UNIQUE(account,request_key)
);
CREATE INDEX IF NOT EXISTS ready_jobs ON jobs(account,state,created);
CREATE TABLE IF NOT EXISTS history (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT NOT NULL,
    job TEXT NOT NULL, state TEXT NOT NULL, at INTEGER NOT NULL,
    actor TEXT NOT NULL, reason TEXT NOT NULL
);
""" + policies.SCHEMA + learning.SCHEMA


class Orchestrator:
    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        # One connection per transaction: separate processes contend on SQLite's
        # write lock, not a Python-only lock. Do not use on a network filesystem.
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _now(self):
        return int(self.clock())

    @staticmethod
    def _job(db, account, job):
        row = db.execute("SELECT * FROM jobs WHERE account=? AND id=?", (account, job)).fetchone()
        if row is None:
            raise Refused("unknown job")
        return dict(row)

    @staticmethod
    def _worker(db, account, worker):
        row = db.execute("SELECT * FROM workers WHERE account=? AND id=?", (account, worker)).fetchone()
        if row is None or not row["enabled"]:
            raise Refused("worker unavailable")
        return dict(row)

    @staticmethod
    def _event(db, account, job, state, now, actor, reason):
        db.execute("INSERT INTO history(account,job,state,at,actor,reason) VALUES(?,?,?,?,?,?)",
                   (account, job, state, now, actor, reason))

    def _move(self, db, row, state, now, actor, reason):
        db.execute("UPDATE jobs SET state=?, changed=? WHERE account=? AND id=?",
                   (state, now, row["account"], row["id"]))
        self._event(db, row["account"], row["id"], state, now, actor, reason)

    def _expire(self, db, account, now):
        # Losing a lease is ambiguous: the external effect might already have
        # happened. Never put an expired job back in the automatic queue.
        rows = db.execute("SELECT * FROM jobs WHERE account=? AND state='running' AND lease_until<=?",
                          (account, now)).fetchall()
        for row in rows:
            self._move(db, row, "uncertain", now, "system", "lease_expired")

    def register(self, account, worker, capabilities, projects):
        """Trusted owner operation. Registration is immutable; revoke and use a new ID to change scope."""
        account, worker = _token(account), _token(worker)
        capabilities, projects = _names(capabilities), _names(projects)
        if not set(capabilities) <= CAPABILITIES:
            raise Refused("unknown capability")
        if "device.check_in" in capabilities:
            if capabilities != ["device.check_in"] or projects != ["device:" + worker] or not re.fullmatch(r"[a-f0-9]{32}", worker):
                raise Refused("device worker must have an exclusive bound project")
        elif any(project.startswith("device:") for project in projects):
            raise Refused("reserved device project")
        with self._tx() as db:
            found = db.execute("SELECT * FROM workers WHERE account=? AND id=?", (account, worker)).fetchone()
            if found:
                if not found["enabled"] or found["capabilities"] != _dump(capabilities) or found["projects"] != _dump(projects):
                    raise Refused("worker ID already registered or revoked")
                return
            db.execute("INSERT INTO workers VALUES(?,?,?,?,1,NULL)",
                       (account, worker, _dump(capabilities), _dump(projects)))

    def revoke(self, account, worker):
        account, worker = _token(account), _token(worker)
        with self._tx() as db:
            now = self._now()
            self._worker(db, account, worker)
            db.execute("UPDATE workers SET enabled=0 WHERE account=? AND id=?", (account, worker))
            for rule in db.execute("SELECT * FROM policies WHERE account=? AND state='active'", (account,)).fetchall():
                if json.loads(rule["spec"])["worker"] == worker:
                    policies.revoke(self, db, account, rule["id"], now)
            rows = db.execute("SELECT * FROM jobs WHERE account=? AND worker=? AND state='running'",
                              (account, worker)).fetchall()
            for row in rows:
                self._move(db, row, "uncertain", now, "owner", "worker_revoked")

    def propose(self, account, request_key, capability, project, *, trigger="direct", priority=5,
                not_before=None, dependencies=(), task_id=None, prepare_digest=None):
        """No free-form commands or payloads. All triggers require owner approval in W1-W3."""
        account, request_key, project = _token(account), _token(request_key), _token(project)
        if request_key.startswith("auto:"):
            raise Refused("reserved request key")
        if capability not in CAPABILITIES or trigger not in TRIGGERS:
            raise Refused("unknown capability or trigger")
        if capability == "device.check_in":
            if not re.fullmatch(r"device:[a-f0-9]{32}", project) or trigger != "direct" or dependencies or not_before is not None:
                raise Refused("device check-in requires direct approval for an exact device worker")
        elif project.startswith("device:"):
            raise Refused("reserved device project")
        priority = _integer(priority, 0, 9)
        if not isinstance(dependencies, (list, tuple)) or len(dependencies) > MAX_DEPENDENCIES:
            raise Refused("invalid dependencies")
        deps = sorted({_token(d) for d in dependencies})
        if len(deps) != len(dependencies) or (trigger == "after" and not deps):
            raise Refused("missing or duplicate dependency")
        if trigger == "schedule":
            not_before = _integer(not_before, 0, 2**53 - 1)
        elif not_before is not None:
            raise Refused("only schedule accepts not_before")
        if task_id is not None:
            task_id = _token(task_id)
        spec = _dump({"capability": capability, "project": project, "trigger": trigger,
                      "priority": priority, "not_before": not_before, "dependencies": deps,
                      "task_id": task_id})
        if prepare_digest is not None:
            if capability != "code.prepare" or not isinstance(prepare_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", prepare_digest):
                raise Refused("invalid preparation manifest digest")
            # Preserve byte-identical legacy specifications and idempotency.
            data = json.loads(spec)
            data["prepare_digest"] = prepare_digest
            spec = _dump(data)
        with self._tx() as db:
            existing = db.execute("SELECT * FROM jobs WHERE account=? AND request_key=?",
                                  (account, request_key)).fetchone()
            if existing:
                if existing["spec"] != spec:
                    raise Refused("idempotency key conflicts with immutable spec")
                return existing["id"]
            if capability == "device.check_in":
                target = self._worker(db, account, project[len("device:"):])
                if json.loads(target["capabilities"]) != ["device.check_in"] or json.loads(target["projects"]) != [project]:
                    raise Refused("device worker scope mismatch")
            # Only existing same-account jobs are dependencies, and specs cannot
            # change after creation: a dependency cycle cannot be constructed.
            for dep in deps:
                self._job(db, account, dep)
            count = db.execute("SELECT count(*) FROM jobs WHERE account=? AND state IN "
                               "('proposed','queued','running','review','uncertain')", (account,)).fetchone()[0]
            if count >= MAX_OPEN:
                raise Refused("too many open jobs")
            now, job = self._now(), uuid.uuid4().hex
            db.execute("INSERT INTO jobs(account,id,request_key,spec,state,created,changed) VALUES(?,?,?,?,?,?,?)",
                       (account, job, request_key, spec, "proposed", now, now))
            self._event(db, account, job, "proposed", now, "requester", trigger)
            return job

    def approve(self, account, job):
        """Trusted owner operation: approve this exact immutable job, not arbitrary future jobs."""
        account, job = _token(account), _token(job)
        with self._tx() as db:
            row = self._job(db, account, job)
            if row["state"] != "proposed":
                raise Refused("not proposed")
            self._move(db, row, "queued", self._now(), "owner", "approved")

    def _ready(self, db, row, worker, now):
        spec = json.loads(row["spec"])
        if spec["capability"] == "device.check_in" and spec["project"] != "device:" + worker["id"]:
            return False
        if "policy_id" in spec and (spec.get("assigned_worker") != worker["id"] or not policies.permits(db, row["account"], spec, now)):
            return False
        if spec["capability"] not in json.loads(worker["capabilities"]) or spec["project"] not in json.loads(worker["projects"]):
            return False
        if spec["not_before"] is not None and now < spec["not_before"]:
            return False
        return all(self._job(db, row["account"], dep)["state"] == "succeeded" for dep in spec["dependencies"])

    def claim(self, account, worker, lease_seconds=30, job_id=None):
        account, worker = _token(account), _token(worker)
        lease_seconds = _integer(lease_seconds, 1, MAX_LEASE)
        if job_id is not None:
            job_id = _token(job_id)
        with self._tx() as db:
            now = self._now()
            self._expire(db, account, now)
            registered = self._worker(db, account, worker)
            policies.sweep(self, db, account, now)
            if job_id is None:
                policies.tick(self, db, account, worker, now)
            # Idle polling does not rewrite the sealed repository on every request.
            if registered["last_seen"] is None or now - registered["last_seen"] >= 30:
                db.execute("UPDATE workers SET last_seen=? WHERE account=? AND id=?", (now, account, worker))
            # One unresolved running/uncertain job per worker. An expired worker
            # may still be executing, so owner reconciliation is required first.
            busy = db.execute("SELECT 1 FROM jobs WHERE account=? AND worker=? AND state IN ('running','uncertain')",
                              (account, worker)).fetchone()
            if busy:
                return None
            rows = db.execute("SELECT * FROM jobs WHERE account=? AND state='queued'", (account,)).fetchall()
            rows = sorted(rows, key=lambda row: (-json.loads(row["spec"])["priority"], row["created"], row["id"]))
            for row in rows:
                if job_id is not None and row["id"] != job_id:
                    continue
                if not self._ready(db, row, registered, now):
                    continue
                db.execute("UPDATE jobs SET worker=?, fence=fence+1, lease_until=?, deadline=? WHERE account=? AND id=?",
                           (worker, now + lease_seconds, now + MAX_RUNTIME, account, row["id"]))
                self._move(db, row, "running", now, worker, "claimed")
                return self._public(self._job(db, account, row["id"]))
            return None

    def _active(self, db, account, worker, job, fence, now):
        self._worker(db, account, worker)
        row = self._job(db, account, job)
        spec = json.loads(row["spec"])
        if "policy_id" in spec and not policies.permits(db, account, spec, now):
            raise Refused("policy no longer active")
        if (row["state"] != "running" or row["worker"] != worker
                or row["fence"] != fence or row["lease_until"] <= now):
            raise Refused("stale or unauthorized lease")
        return row

    def heartbeat(self, account, worker, job, fence, lease_seconds=30):
        account, worker, job = _token(account), _token(worker), _token(job)
        fence = _integer(fence, 1, 2**53 - 1)
        lease_seconds = _integer(lease_seconds, 1, MAX_LEASE)
        with self._tx() as db:
            now = self._now()
            row = self._active(db, account, worker, job, fence, now)
            until = min(row["deadline"], now + lease_seconds)
            db.execute("UPDATE jobs SET lease_until=? WHERE account=? AND id=?", (until, account, job))
            db.execute("UPDATE workers SET last_seen=? WHERE account=? AND id=?", (now, account, worker))
            return until

    def report(self, account, worker, job, fence, *, outcome, artifact=None):
        """A worker's report is not success. Only a separate trusted verification can release dependents."""
        account, worker, job = _token(account), _token(worker), _token(job)
        fence = _integer(fence, 1, 2**53 - 1)
        if outcome not in {"completed", "failed", "unknown"}:
            raise Refused("invalid outcome")
        if artifact is not None:
            artifact = _token(artifact)
        result = _dump({"outcome": outcome, "artifact": artifact})
        with self._tx() as db:
            now = self._now()
            self._worker(db, account, worker)
            row = self._job(db, account, job)
            # Lost acknowledgement can be retried, never a different result.
            if row["state"] in {"review", "succeeded", "failed", "uncertain"} and row["worker"] == worker and row["fence"] == fence and row["result"] == result:
                return self._public(row)
            row = self._active(db, account, worker, job, fence, now)
            db.execute("UPDATE jobs SET result=? WHERE account=? AND id=?", (result, account, job))
            self._move(db, row, "review" if outcome != "unknown" else "uncertain", now, worker, "reported")
            return self._public(self._job(db, account, job))

    def verify(self, account, job, *, accepted):
        """Trusted owner/verifier decision; worker cannot call this via its future adapter."""
        account, job = _token(account), _token(job)
        if type(accepted) is not bool:
            raise Refused("invalid verification")
        with self._tx() as db:
            row = self._job(db, account, job)
            if row["state"] != "review":
                raise Refused("not awaiting verification")
            if accepted and json.loads(row["result"])["outcome"] != "completed":
                raise Refused("worker did not report completion")
            self._move(db, row, "succeeded" if accepted else "failed", self._now(), "verifier", "verified")

    def cancel(self, account, job):
        account, job = _token(account), _token(job)
        with self._tx() as db:
            row = self._job(db, account, job)
            if row["state"] in {"proposed", "queued"}:
                state = "cancelled"
            elif row["state"] in {"running", "review"}:
                state = "uncertain"
            else:
                raise Refused("cannot cancel this state")
            self._move(db, row, state, self._now(), "owner", "cancel_requested")

    def reconcile(self, account, job, *, completed):
        """Owner attests the worker has stopped and independently checks the actual effect.
        Never auto-retry; a new explicit job is needed for another attempt.
        """
        account, job = _token(account), _token(job)
        if type(completed) is not bool:
            raise Refused("invalid reconciliation")
        with self._tx() as db:
            now = self._now()
            self._expire(db, account, now)
            row = self._job(db, account, job)
            if row["state"] != "uncertain":
                raise Refused("not uncertain")
            self._move(db, row, "succeeded" if completed else "failed", now, "owner", "reconciled")

    @staticmethod
    def _public(row):
        result = dict(row)
        result["spec"] = json.loads(result["spec"])
        result["result"] = json.loads(result["result"]) if result["result"] else None
        return result

    def get(self, account, job):
        account, job = _token(account), _token(job)
        with self._tx() as db:
            now = self._now()
            self._expire(db, account, now)
            policies.sweep(self, db, account, now)
            return self._public(self._job(db, account, job))

    def history(self, account, job):
        account, job = _token(account), _token(job)
        with self._tx() as db:
            self._job(db, account, job)
            return [dict(row) for row in db.execute(
                "SELECT state,at,actor,reason FROM history WHERE account=? AND job=? ORDER BY seq",
                (account, job))]

    def create_policy(self, account, policy, spec):
        account, policy = _token(account), _token(policy)
        with self._tx() as db:
            return policies.create(self, db, account, policy, spec, self._now())

    def revoke_policy(self, account, policy):
        account, policy = _token(account), _token(policy)
        with self._tx() as db:
            policies.revoke(self, db, account, policy, self._now())

    def delegate(self, account, policy, client, event):
        account, policy, client, event = map(_token, (account, policy, client, event))
        with self._tx() as db:
            now = self._now()
            self._expire(db, account, now)
            policies.sweep(self, db, account, now)
            return policies.delegate(self, db, account, policy, client, event, now)

    def list_policies(self, account):
        account = _token(account)
        with self._tx() as db:
            policies.sweep(self, db, account, self._now())
            return [policies.public(row) for row in db.execute(
                "SELECT * FROM policies WHERE account=? ORDER BY created,id", (account,))]

    def record_feedback(self, account, job, *, model=None, cost_cents=None, reason="none"):
        account, job = _token(account), _token(job)
        with self._tx() as db:
            return learning.feedback(self, db, account, job, model, cost_cents, reason, self._now())

    def recommend(self, account, project, capability):
        account, project, capability = map(_token, (account, project, capability))
        with self._tx() as db:
            return learning.recommend(db, account, project, capability, self._now())
