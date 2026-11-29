"""P2: retention of the workers repository, backup with quarantine on restore, account deletion.

Real sealed repositories, a fake clock, the real backup/restore and authenticated ASGI routes.
No real worker, network, credential or model call.
"""
import os

import pytest

pytest.importorskip("cryptography")

from src.infinito3 import remote_workers_store as store_module
from src.infinito3.remote_workers_store import MAINTENANCE, RESTORED, SealedOrchestrator

KEY = bytes(range(32))
DAY = 86400
T0 = 20000 * DAY + 3600  # one hour into a UTC day


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


def repository(tmp_path, clock):
    return SealedOrchestrator(tmp_path / "alice", KEY, "alice", clock=clock)


def run(repo, key, worker, *, outcome="completed", verify=True):
    job = repo.propose("alice", key, "code.prepare", "app")
    repo.approve("alice", job)
    claimed = repo.claim("alice", worker, job_id=job)
    repo.report("alice", worker, job, claimed["fence"], outcome=outcome, artifact="sha256:abc")
    if verify:
        repo.verify("alice", job, accepted=True)
    return job


def states(repo):
    return {job["request_key"]: job["state"] for job in repo.overview()["jobs"]}


def test_retention_prunes_only_old_finished_jobs(tmp_path):
    clock = Clock()
    repo = repository(tmp_path, clock)
    for worker in ("w1", "w2", "w3"):
        repo.register("alice", worker, ["code.prepare"], ["app"])
    done = run(repo, "done", "w1")
    repo.record_feedback("alice", done, reason="none")
    cancelled = repo.propose("alice", "cancelled", "code.prepare", "app")
    repo.cancel("alice", cancelled)
    repo.propose("alice", "waiting-approval", "code.prepare", "app")
    run(repo, "waiting-review", "w2", verify=False)
    running = repo.propose("alice", "uncertain", "code.prepare", "app")
    repo.approve("alice", running)
    repo.claim("alice", "w3", job_id=running)
    repo.cancel("alice", running)  # running -> uncertain: the owner must reconcile

    clock.now = T0 + (store_module.RETENTION_DAYS - 1) * DAY
    assert len(repo.overview()["jobs"]) == 5 and repo.overview()["maintenance"] == []

    clock.now = T0 + (store_module.RETENTION_DAYS + 1) * DAY
    overview = repo.overview()
    assert states(repo) == {"waiting-approval": "proposed", "waiting-review": "review", "uncertain": "uncertain"}
    assert overview["feedback"] == []
    [record] = overview["maintenance"]
    assert record["state"] == "retained" and record["reason"].startswith("pruned jobs=2 history=")
    assert "feedback=1" in record["reason"]
    assert overview["retention_days"] == store_module.RETENTION_DAYS
    # Pruned history is gone with its job; what is still open keeps all of its own.
    assert [h["state"] for h in repo.history("alice", running)] == ["proposed", "queued", "running", "uncertain"]
    # Retention runs at most once a UTC day: later calls the same day record nothing more.
    clock.now += 3600
    repo.overview()
    assert len(repo.overview()["maintenance"]) == 1
    # A pruned idempotency key starts a new proposal, which again waits for the owner.
    again = repo.propose("alice", "done", "code.prepare", "app")
    assert again != done and repo.get("alice", again)["state"] == "proposed"


def test_retention_keeps_dependencies_and_policy_parents(tmp_path):
    from src.infinito3.worker_policies import CAPABILITY
    clock = Clock()
    repo = repository(tmp_path, clock)
    repo.register("alice", "w1", ["code.prepare"], ["app"])
    repo.register("alice", "static", [CAPABILITY], ["app"])
    needed = run(repo, "needed", "w1")
    repo.propose("alice", "follows", "code.prepare", "app", trigger="after", dependencies=[needed])
    first = run(repo, "first", "w1")
    second = repo.propose("alice", "second", "code.prepare", "app", trigger="after", dependencies=[first])
    repo.cancel("alice", second)  # both finished: both may go
    parent = run(repo, "parent", "w1")
    repo.create_policy("alice", "after-parent", {
        "worker": "static", "project": "app", "trigger": "after", "client": None, "parent": parent,
        "starts": T0, "expires": T0 + 600, "interval": 60, "max_runs": 1})
    clock.now = T0 + (store_module.RETENTION_DAYS + 1) * DAY
    kept = states(repo)
    assert kept == {"needed": "succeeded", "follows": "proposed", "parent": "succeeded"}
    assert repo.list_policies("alice")[0]["state"] == "expired"


def test_jobs_of_a_policy_still_active_wait_for_the_next_day(tmp_path):
    from src.infinito3.worker_policies import CAPABILITY
    clock = Clock()
    repo = repository(tmp_path, clock)
    repo.register("alice", "static", [CAPABILITY], ["app"])
    repo.create_policy("alice", "daily", {
        "worker": "static", "project": "app", "trigger": "schedule", "client": None, "parent": None,
        "starts": T0, "expires": T0 + 600, "interval": 60, "max_runs": 1})
    job = repo.claim("alice", "static")  # the policy dispatches one review
    repo.report("alice", "static", job["id"], job["fence"], outcome="completed")
    repo.verify("alice", job["id"], accepted=True)
    clock.now = T0 + (store_module.RETENTION_DAYS + 1) * DAY
    # Retention runs before the policy sweep: the policy is still active in the snapshot, so its
    # job (and the auto: key that stops the policy from repeating it) stays one more day.
    assert len(repo.overview()["jobs"]) == 1
    assert repo.list_policies("alice")[0]["state"] == "expired"
    clock.now += DAY
    assert repo.overview()["jobs"] == []


def test_retention_is_atomic_and_saved_before_the_operation(tmp_path, monkeypatch):
    clock = Clock()
    repo = repository(tmp_path, clock)
    repo.register("alice", "w1", ["code.prepare"], ["app"])
    run(repo, "done", "w1")
    sealed = tmp_path / "alice" / "workers.sealed"
    before = sealed.read_bytes()
    clock.now = T0 + (store_module.RETENTION_DAYS + 1) * DAY

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    with monkeypatch.context() as patch:
        patch.setattr("src.infinito3.remote_workers_store.os.replace", fail)
        with pytest.raises(OSError):
            repo.overview()
    assert sealed.read_bytes() == before
    assert not [p for p in sealed.parent.iterdir() if p.name.startswith(".workers-")]
    # A refused operation does not undo the pruning saved before it.
    with pytest.raises(ValueError):
        repo.approve("alice", "0" * 32)
    assert SealedOrchestrator(tmp_path / "alice", KEY, "alice", clock=clock).overview()["jobs"] == []


def test_quarantine_after_restore_is_applied_once(tmp_path):
    from src.infinito3.worker_policies import CAPABILITY
    clock = Clock()
    repo = repository(tmp_path, clock)
    repo.register("alice", "w1", ["code.prepare"], ["app"])
    repo.register("alice", "static", [CAPABILITY], ["app"])
    repo.create_policy("alice", "daily", {
        "worker": "static", "project": "app", "trigger": "schedule", "client": None, "parent": None,
        "starts": T0 + 3600, "expires": T0 + 7200, "interval": 60, "max_runs": 1})
    done = run(repo, "done", "w1")
    queued = repo.propose("alice", "queued", "code.prepare", "app")
    repo.approve("alice", queued)
    marker = tmp_path / "alice" / RESTORED
    marker.write_text("restore-1", encoding="ascii")
    overview = repo.overview()
    assert not marker.exists()
    assert [w["enabled"] for w in overview["workers"]] == [False, False]
    assert overview["policies"][0]["state"] == "revoked"
    assert states(repo) == {"done": "succeeded", "queued": "uncertain"}
    assert repo.history("alice", queued)[-1]["reason"] == "restored_from_backup"
    assert repo.get("alice", done)["state"] == "succeeded"
    # A crash between saving the quarantine and removing the marker: applying it again is a no-op.
    repo.register("alice", "w2", ["code.prepare"], ["app"])
    fresh = repo.propose("alice", "after-restore", "code.prepare", "app")
    marker.write_text("restore-1", encoding="ascii")
    assert repo.get("alice", fresh)["state"] == "proposed"
    assert {w["id"]: w["enabled"] for w in repo.overview()["workers"]}["w2"] is True
    assert [m["state"] for m in repo.overview()["maintenance"]] == ["quarantined"]


# Backup and restore through the real routes and remote_backup.

@pytest.fixture
def served(tmp_path, monkeypatch):
    # The accounts allowed to use workers (P3, INFINITO_WORKERS_ACCOUNTS); without that check it changes nothing.
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    pytest.importorskip("starlette")
    pytest.importorskip("mcp.server.mcpserver")
    from starlette.applications import Starlette
    from src.infinito3 import remote_workers as api
    from src.infinito3.remote_accounts import Accounts, Grants
    from src.infinito3.remote_memory import SESSION

    data = tmp_path / "server"

    def start():
        accounts, grants = Accounts(data), Grants(data)
        key = accounts.open("alice", PASSWORD) if accounts.exists("alice") else accounts.create("alice", PASSWORD)[0]
        session = grants.issue(SESSION, client_id="", seconds=900, account="alice", key=key, data={"csrf": "c"})
        return {"app": Starlette(routes=api.routes(accounts, grants)), "accounts": accounts, "grants": grants,
                "session": session}

    return data, start


PASSWORD = "a sufficiently long testing password"


def owner(world, action=None, **args):
    from src.infinito3.remote_workers import OWNER_PATH
    from tests.test_remote_workers_v3 import call
    return call(world["app"], OWNER_PATH, method="GET" if action is None else "POST",
                data={"action": action, **args}, cookie=world["session"], csrf="c")


def as_worker(world, credential, action, **args):
    from src.infinito3.remote_workers import WORKER_PATH
    from tests.test_remote_workers_v3 import call
    return call(world["app"], WORKER_PATH, token=credential["token"], data={"action": action, **args})


def test_backup_round_trip_quarantines_the_restored_repository(served, tmp_path):
    from src.infinito3.remote_backup import backup, restore
    data, start = served
    world = start()
    enrolled = [owner(world, "enroll", capabilities=["code.prepare"], projects=["app"])[1] for _ in range(3)]
    jobs = {}
    for name in ("running", "queued", "proposed", "done", "review"):
        jobs[name] = owner(world, "propose", request_key=name, capability="code.prepare", project="app")[1]["job"]
    for name in ("running", "queued", "done", "review"):
        assert owner(world, "approve", job=jobs[name])[0] == 200
    assert as_worker(world, enrolled[0], "claim", job_id=jobs["running"])[0] == 200
    for credential, name in ((enrolled[1], "done"), (enrolled[2], "review")):
        claimed = as_worker(world, credential, "claim", job_id=jobs[name])[1]["job"]
        assert as_worker(world, credential, "report", job=jobs[name], fence=claimed["fence"],
                         outcome="completed", artifact="sha256:abc")[0] == 200
    assert owner(world, "verify", job=jobs["done"], accepted=True)[0] == 200

    said = backup(data, tmp_path / "copies")
    assert "Saved" in said
    [copy] = list((tmp_path / "copies").iterdir())
    world["grants"]._db.close()  # the service is stopped for a restore
    message = restore(copy, data)
    assert "1 workers repositories are quarantined" in message
    assert (data / "accounts" / "alice" / "workers.sealed").exists()
    assert (data / "accounts" / "alice" / RESTORED).exists()

    world = start()
    # Worker grants lived in grants.db, which a copy never holds: every old credential is refused.
    assert all(as_worker(world, credential, "claim")[0] == 401 for credential in enrolled)
    status, overview = owner(world)
    assert status == 200 and not (data / "accounts" / "alice" / RESTORED).exists()
    assert [worker["enabled"] for worker in overview["workers"]] == [False] * 3
    by_key = {job["request_key"]: job["state"] for job in overview["jobs"]}
    assert by_key == {"running": "uncertain", "queued": "uncertain", "proposed": "uncertain",
                      "done": "succeeded", "review": "uncertain"}
    assert overview["maintenance"][0]["state"] == "quarantined"
    # Nothing can be claimed until the owner reconciles: not even by a worker enrolled afterwards.
    fresh = owner(world, "enroll", capabilities=["code.prepare"], projects=["app"])[1]
    assert as_worker(world, fresh, "claim") == (200, {"job": None})
    assert owner(world, "approve", job=jobs["queued"])[0] == 409
    status, reconciled = owner(world, "reconcile", job=jobs["queued"], completed=False)
    assert status == 200 and reconciled["job"]["state"] == "failed"
    # Restoring is not permission to repeat work: the old request key does not reopen it.
    status, again = owner(world, "propose", request_key="queued", capability="code.prepare", project="app")
    assert status == 200 and again["job"] == jobs["queued"]


def test_a_copy_with_an_unsealed_workers_file_is_refused(tmp_path):
    from src.infinito3.remote_backup import backup
    data = tmp_path / "server"
    folder = data / "accounts" / "ana"
    folder.mkdir(parents=True)
    (folder / "workers.sealed").write_bytes(b'{"jobs": []}')
    with pytest.raises(ValueError, match="workers.sealed is not sealed"):
        backup(data, tmp_path / "copies")
    assert not [p for p in (tmp_path / "copies").iterdir() if p.name.endswith(".tar.gz")]


@pytest.mark.parametrize("drop_grants", [True, False])
def test_deleting_an_account_removes_its_workers_repository_with_a_claim_active(served, drop_grants):
    data, start = served
    world = start()
    credential = owner(world, "enroll", capabilities=["code.prepare"], projects=["app"])[1]
    job = owner(world, "propose", request_key="r-1", capability="code.prepare", project="app")[1]["job"]
    owner(world, "approve", job=job)
    claimed = as_worker(world, credential, "claim")[1]["job"]
    assert claimed["state"] == "running"
    folder = world["accounts"].memory_folder("alice")
    assert (folder / "workers.sealed").exists()
    # What `infinito-remote remove` does (remote.py): the account, then its grants.
    assert world["accounts"].remove("alice")
    if drop_grants:
        world["grants"].drop_account("alice")
    assert not folder.exists()
    assert as_worker(world, credential, "heartbeat", job=job, fence=claimed["fence"])[0] == 401
    assert as_worker(world, credential, "claim")[0] == 401
    assert not folder.exists()  # a refused worker call does not bring the folder back
