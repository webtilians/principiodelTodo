"""W6 policy engine. Only static local reviews may be automatically delegated.

All helpers run inside the orchestration repository's existing transaction.
Policy IDs are immutable versions; replacing a policy means revoking it and
creating a different ID. There is no inferred authority from memories.
"""
import hashlib
import json
import uuid

CAPABILITY = "code.static_review"
MAX_POLICIES = 64
MAX_RUNS = 30
MIN_INTERVAL = 60
MAX_DURATION = 7 * 86400
OPEN = ("queued", "running", "review", "uncertain")
FIELDS = ("account", "id", "spec", "state", "created", "runs", "next_due", "last_run")
SCHEMA = """
CREATE TABLE IF NOT EXISTS policies (
    account TEXT NOT NULL, id TEXT NOT NULL, spec TEXT NOT NULL,
    state TEXT NOT NULL, created INTEGER NOT NULL, runs INTEGER NOT NULL,
    next_due INTEGER NOT NULL, last_run INTEGER,
    PRIMARY KEY(account,id)
);
"""


def validate(spec, now):
    from .worker_orchestrator import Refused, _token, _integer
    if not isinstance(spec, dict) or set(spec) != {
            "worker", "project", "trigger", "client", "parent",
            "starts", "expires", "interval", "max_runs"}:
        raise Refused("invalid policy fields")
    spec = dict(spec)
    _token(spec["worker"])
    _token(spec["project"])
    _integer(spec["starts"], max(0, now - MAX_DURATION), now + MAX_DURATION)
    _integer(spec["expires"], max(now + 1, spec["starts"] + 1), min(now + MAX_DURATION, spec["starts"] + MAX_DURATION))
    _integer(spec["interval"], MIN_INTERVAL, MAX_DURATION)
    _integer(spec["max_runs"], 1, MAX_RUNS)
    trigger = spec["trigger"]
    if trigger not in ("schedule", "after", "supervisor"):
        raise Refused("invalid policy trigger")
    if trigger == "supervisor":
        _token(spec["client"])
    elif spec["client"] is not None:
        raise Refused("unexpected client")
    if trigger == "after":
        _token(spec["parent"])
        if spec["max_runs"] != 1:
            raise Refused("completion policy is one-shot")
    elif spec["parent"] is not None:
        raise Refused("unexpected parent")
    return spec


def get(db, account, policy):
    from .worker_orchestrator import Refused
    row = db.execute("SELECT * FROM policies WHERE account=? AND id=?", (account, policy)).fetchone()
    if row is None:
        raise Refused("unknown policy")
    return dict(row)


def public(row):
    return {**dict(row), "spec": json.loads(row["spec"])}


def create(engine, db, account, policy, spec, now):
    from .worker_orchestrator import Refused, _dump
    existing = db.execute("SELECT * FROM policies WHERE account=? AND id=?", (account, policy)).fetchone()
    if existing:
        if existing["spec"] != _dump(spec):
            raise Refused("immutable policy conflict")
        return public(existing)
    spec = validate(spec, now)
    worker = engine._worker(db, account, spec["worker"])
    if json.loads(worker["capabilities"]) != [CAPABILITY] or spec["project"] not in json.loads(worker["projects"]):
        raise Refused("policy needs dedicated static-only worker")
    if spec["parent"] is not None:
        parent = engine._job(db, account, spec["parent"])
        if json.loads(parent["spec"])["project"] != spec["project"]:
            raise Refused("parent project mismatch")
    if db.execute("SELECT count(*) FROM policies WHERE account=?", (account,)).fetchone()[0] >= MAX_POLICIES:
        raise Refused("policy capacity")
    db.execute("INSERT INTO policies VALUES(?,?,?,?,?,?,?,?)",
               (account, policy, _dump(spec), "active", now, 0, spec["starts"], None))
    return public(get(db, account, policy))


def permits(db, account, spec, now):
    row = db.execute("SELECT * FROM policies WHERE account=? AND id=?", (account, spec.get("policy_id"))).fetchone()
    if row is None or row["state"] != "active":
        return False
    rule = json.loads(row["spec"])
    return (rule["starts"] <= now < rule["expires"] and spec["capability"] == CAPABILITY
            and spec["project"] == rule["project"] and spec.get("assigned_worker") == rule["worker"]
            and spec["trigger"] == rule["trigger"])


def sweep(engine, db, account, now):
    db.execute("UPDATE policies SET state='expired' WHERE account=? AND state='active' "
               "AND json_extract(spec, '$.expires')<=?", (account, now))
    # Revoke expired policy work before claim/heartbeat. Running jobs become
    # uncertain, never silently requeued or reported successful.
    for row in db.execute("SELECT * FROM jobs WHERE account=? AND state IN ('queued','running')",
                          (account,)).fetchall():
        spec = json.loads(row["spec"])
        if "policy_id" in spec and not permits(db, account, spec, now):
            engine._move(db, row, "uncertain" if row["state"] == "running" else "cancelled",
                         now, "system", "policy_inactive")


def revoke(engine, db, account, policy, now):
    get(db, account, policy)
    db.execute("UPDATE policies SET state='revoked' WHERE account=? AND id=?", (account, policy))
    sweep(engine, db, account, now)


def dispatch(engine, db, account, row, now, event=None):
    from .worker_orchestrator import Refused, MAX_OPEN, _dump
    spec = json.loads(row["spec"])
    policy = row["id"]
    # Stable event identity, independent of retries. Scheduled missed windows
    # coalesce to one run, and never accumulate a backlog of recurring work.
    slot = event if spec["trigger"] == "supervisor" else (
        spec["parent"] if spec["trigger"] == "after" else str(row["runs"]))
    key = "auto:" + hashlib.sha256(_dump([policy, slot]).encode()).hexdigest()
    prior = db.execute("SELECT * FROM jobs WHERE account=? AND request_key=?", (account, key)).fetchone()
    if prior:
        if json.loads(prior["spec"]).get("policy_id") != policy:
            raise Refused("reserved request key conflict")
        return prior["id"]
    if (row["state"] != "active" or not spec["starts"] <= now < spec["expires"]
            or row["runs"] >= spec["max_runs"] or now < row["next_due"]):
        return None
    try:
        worker = engine._worker(db, account, spec["worker"])
    except Refused:
        return None
    if json.loads(worker["capabilities"]) != [CAPABILITY] or spec["project"] not in json.loads(worker["projects"]):
        return None
    if spec["trigger"] == "after" and engine._job(db, account, spec["parent"])["state"] != "succeeded":
        return None
    count = 0
    for job in db.execute("SELECT spec,state FROM jobs WHERE account=?", (account,)):
        if job["state"] in OPEN:
            count += 1
            if json.loads(job["spec"]).get("policy_id") == policy:
                return None
        elif job["state"] == "proposed":
            count += 1
    if count >= MAX_OPEN:
        return None
    job = uuid.uuid4().hex
    job_spec = {"capability": CAPABILITY, "project": spec["project"], "trigger": spec["trigger"],
                "priority": 5, "not_before": None, "dependencies": [spec["parent"]] if spec["parent"] else [],
                "task_id": None, "policy_id": policy, "assigned_worker": spec["worker"]}
    db.execute("INSERT INTO jobs(account,id,request_key,spec,state,created,changed) VALUES(?,?,?,?,?,?,?)",
               (account, job, key, _dump(job_spec), "queued", now, now))
    engine._event(db, account, job, "queued", now, "policy:" + policy, "authorized_" + spec["trigger"])
    db.execute("UPDATE policies SET runs=runs+1,next_due=?,last_run=? WHERE account=? AND id=?",
               (now + spec["interval"], now, account, policy))
    return job


def tick(engine, db, account, worker, now):
    for row in db.execute("SELECT * FROM policies WHERE account=? AND state='active' ORDER BY created,id",
                          (account,)).fetchall():
        spec = json.loads(row["spec"])
        if spec["worker"] == worker and spec["trigger"] != "supervisor":
            dispatch(engine, db, account, dict(row), now)


def delegate(engine, db, account, policy, client, event, now):
    from .worker_orchestrator import Refused
    row = get(db, account, policy)
    spec = json.loads(row["spec"])
    if spec["trigger"] != "supervisor" or spec["client"] != client:
        raise Refused("client is not authorized by this policy")
    return dispatch(engine, db, account, row, now, event)
