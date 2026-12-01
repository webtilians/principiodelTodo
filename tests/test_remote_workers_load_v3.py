"""P4: concurrency, crash and load tests of the sealed workers repository (W4, "Before enabling a pilot").

Real sealed repositories, real processes, real crashes (os._exit) and the authenticated ASGI routes.
Run in the Linux server CI job and on Windows. No real worker, network peer, credential or model call.
"""
import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("cryptography")

from src.infinito3 import remote_workers_store as store_module
from src.infinito3.remote_workers_store import SealedOrchestrator
from src.infinito3.worker_orchestrator import Refused

KEY = bytes(range(32))
WORKERS = [f"w{n}" for n in range(8)]


def repository(folder, clock=time.time):
    return SealedOrchestrator(Path(folder), KEY, "alice", clock=clock)


def prepared(folder):
    repo = repository(folder)
    for worker in WORKERS:
        repo.register("alice", worker, ["code.prepare"], ["app"])
    job = repo.propose("alice", "only-one", "code.prepare", "app")
    repo.approve("alice", job)
    return repo, job


def claim_in_process(folder, worker, ready, start, results):
    """Run in a separate process: say it is ready, wait for the start signal, then claim."""
    repo = repository(folder)
    ready.put(worker)
    start.wait(60)
    try:
        found = repo.claim("alice", worker)
        results.put((worker, found and found["id"], found and found["fence"]))
    except Exception as error:  # pragma: no cover - reported to the parent
        results.put((worker, "error", repr(error)))


def test_threads_and_processes_claiming_one_job_only_one_wins(tmp_path):
    repo, job = prepared(tmp_path)
    context = multiprocessing.get_context("spawn")
    ready, start, results = context.Queue(), context.Event(), context.Queue()
    processes = [context.Process(target=claim_in_process, args=(str(tmp_path), worker, ready, start, results))
                 for worker in WORKERS[:4]]
    for process in processes:
        process.start()
    for _ in processes:  # every process imported and waiting: they all start together
        ready.get(timeout=120)
    barrier = threading.Barrier(4)

    def in_thread(worker):
        barrier.wait(30)
        found = repository(tmp_path).claim("alice", worker)
        return worker, found and found["id"], found and found["fence"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        start.set()
        threaded = list(pool.map(in_thread, WORKERS[4:]))
    for process in processes:
        process.join(60)
        assert process.exitcode == 0
    outcomes = threaded + [results.get(timeout=30) for _ in processes]
    assert not [o for o in outcomes if o[1] == "error"], outcomes
    winners = [o for o in outcomes if o[1]]
    assert len(winners) == 1 and winners[0][1:] == (job, 1)
    winner = winners[0][0]
    history = repo.history("alice", job)
    assert [h["reason"] for h in history].count("claimed") == 1
    # Fencing: a loser cannot act on the job, and the winner's stale fence is refused after expiry.
    loser = next(w for w in WORKERS if w != winner)
    with pytest.raises(Refused):
        repo.heartbeat("alice", loser, job, 1)
    with pytest.raises(Refused):
        repo.report("alice", winner, job, 2, outcome="completed")
    later = repository(tmp_path, clock=lambda: time.time() + 3600)
    assert later.get("alice", job)["state"] == "uncertain"  # an expired lease is never requeued
    with pytest.raises(Refused):
        later.heartbeat("alice", winner, job, 1)
    assert all(later.claim("alice", w) is None for w in WORKERS if w != winner)


def crash_while_saving(folder, stage):
    """Run in a separate process: start approving the job and die at one point of the save."""
    import src.infinito3.remote_workers_store as module
    real_replace, real_fdopen = module.os.replace, module.os.fdopen
    if stage == "torn_temporary":
        class Torn:
            def __init__(self, fd):
                self.fd = fd

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write(self, data):
                os.write(self.fd, data[:len(data) // 2])
                os._exit(17)

        module.os.fdopen = lambda fd, mode: Torn(fd)
    elif stage == "before_rename":
        module.os.replace = lambda *args: os._exit(17)
    elif stage == "after_rename":
        def replace_then_die(*args):
            real_replace(*args)
            os._exit(17)
        module.os.replace = replace_then_die
    repo = repository(folder)
    job = repo.overview()["jobs"][0]["id"]
    repo.approve("alice", job)
    os._exit(0)  # pragma: no cover - only reached if the stage did not crash


@pytest.mark.parametrize("stage, expected", [
    ("torn_temporary", "proposed"), ("before_rename", "proposed"), ("after_rename", "queued")])
def test_a_crash_while_saving_leaves_the_old_or_the_new_snapshot(tmp_path, stage, expected):
    repo = repository(tmp_path)
    job = repo.propose("alice", "r-1", "code.prepare", "app")
    process = multiprocessing.get_context("spawn").Process(target=crash_while_saving, args=(str(tmp_path), stage))
    process.start()
    process.join(60)
    assert process.exitcode == 17
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".workers-")]
    assert len(leftovers) == (0 if stage == "after_rename" else 1)  # the crashed writer's temporary file
    # Never a broken snapshot: the state before or the state after, and the crashed writer's
    # temporary file is removed by the next transaction.
    assert repository(tmp_path).get("alice", job)["state"] == expected
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".workers-")]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["workers.lock", "workers.sealed"]


def test_a_damaged_snapshot_is_refused_never_half_read(tmp_path):
    repo = repository(tmp_path)
    repo.propose("alice", "r-1", "code.prepare", "app")
    sealed = tmp_path / "workers.sealed"
    blob = sealed.read_bytes()
    sealed.write_bytes(blob[:len(blob) // 2])
    with pytest.raises(ValueError, match="authentication"):
        repo.overview()


def full_repository(folder, *, history=10000, history_padding=0):
    """A repository at its limits: 128 workers, 1000 jobs with the largest specs, 10000 history rows."""
    repo = repository(folder)
    token = "p" * 119
    # Recent moments: rows from 1970 would be old enough for a retention window to prune.
    recent = int(time.time()) - 20000
    with repo._tx() as db:
        db.executemany("INSERT INTO workers VALUES(?,?,?,?,1,NULL)", [
            ("alice", f"worker-{n:03d}", json.dumps(sorted(["code.prepare", "code.review", "code.test"])),
             json.dumps([f"{token[:110]}-{n:03d}-{p:02d}" for p in range(20)]), ) for n in range(128)])
        jobs = []
        for n in range(1000):
            spec = {"capability": "code.prepare", "project": "app", "trigger": "after", "priority": 5,
                    "not_before": None, "dependencies": [f"{token[:100]}-{n:04d}-{d:02d}" for d in range(20)],
                    "task_id": token, "prepare_digest": "a" * 64}
            state = "queued" if n < 200 else "succeeded"
            jobs.append(("alice", f"{n:032x}", f"{token[:100]}-{n:04d}", json.dumps(spec, sort_keys=True,
                         separators=(",", ":")), state, recent + n, recent + n))
        db.executemany("INSERT INTO jobs(account,id,request_key,spec,state,created,changed) VALUES(?,?,?,?,?,?,?)", jobs)
        reason = "r" * history_padding if history_padding else "verified"
        db.executemany("INSERT INTO history(account,job,state,at,actor,reason) VALUES(?,?,?,?,?,?)",
                       [("alice", f"{n % 1000:032x}", "succeeded", recent + n, "verifier", reason)
                        for n in range(history)])
    return repo


def timed(action):
    started = time.perf_counter()
    result = action()
    return time.perf_counter() - started, result


def test_snapshot_rebuild_cost_at_the_limits(tmp_path, capsys):
    repo = full_repository(tmp_path / "counts")
    size = (tmp_path / "counts" / "workers.sealed").stat().st_size
    overview, found = timed(repo.overview)
    assert len(found["jobs"]) == 1000 and len(found["workers"]) == 128
    idle_claim, nothing = timed(lambda: repo.claim("alice", "worker-000"))
    assert nothing is None  # no worker covers project "app": nothing claimed, and the snapshot is not rewritten
    full, _ = timed(lambda: pytest.raises(Refused, repo.propose, "alice", "one-more", "code.prepare", "app"))
    # Nearly the same rows with history padded until the plaintext is just under 16 MiB; 10 rows
    # short of the history limit, so that one more write still fits and can be timed.
    plain = size - len(store_module.MAGIC) - 12 - 16  # nonce and tag around the plaintext
    padding = len("verified") + (store_module.MAX_BYTES - plain - 100_000) // 9990
    big = full_repository(tmp_path / "bytes", history=9990, history_padding=padding)
    big_size = (tmp_path / "bytes" / "workers.sealed").stat().st_size
    assert store_module.MAX_BYTES * 0.99 < big_size <= store_module.MAX_BYTES + 64
    big_overview, _ = timed(big.overview)
    write, _ = timed(lambda: big.cancel("alice", f"{0:032x}"))
    with capsys.disabled():
        print(f"\nP4 timings ({os.name}): counts snapshot {size / 2**20:.1f} MiB: overview {overview:.2f}s, "
              f"idle claim {idle_claim:.2f}s, refused propose {full:.2f}s; 16 MiB snapshot {big_size / 2**20:.1f} MiB: "
              f"overview {big_overview:.2f}s, one write {write:.2f}s")
    # Generous bounds: they catch a pathological regression, not a slow CI machine.
    assert max(overview, idle_claim, full, big_overview, write) < 30


# Account deletion and revocation racing a transaction, through the real routes.

@pytest.fixture
def served(tmp_path, monkeypatch):
    pytest.importorskip("starlette")
    pytest.importorskip("mcp.server.mcpserver")
    from starlette.applications import Starlette
    from src.infinito3 import remote_workers as api
    from src.infinito3.remote_accounts import Accounts, Grants
    from src.infinito3.remote_memory import SESSION
    # The accounts allowed to use workers (P3, INFINITO_WORKERS_ACCOUNTS); without that check it changes nothing.
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    accounts, grants = Accounts(tmp_path), Grants(tmp_path)
    key, _ = accounts.create("alice", "a sufficiently long testing password")
    session = grants.issue(SESSION, client_id="", seconds=900, account="alice", key=key, data={"csrf": "c"})
    return {"app": Starlette(routes=api.routes(accounts, grants)), "accounts": accounts, "grants": grants,
            "session": session, "key": key}


def owner(world, action=None, **args):
    from src.infinito3.remote_workers import OWNER_PATH
    from tests.test_remote_workers_v3 import call
    return call(world["app"], OWNER_PATH, method="GET" if action is None else "POST",
                data={"action": action, **args}, cookie=world["session"], csrf="c")


def as_worker(world, credential, action, **args):
    from src.infinito3.remote_workers import WORKER_PATH
    from tests.test_remote_workers_v3 import call
    return call(world["app"], WORKER_PATH, token=credential["token"], data={"action": action, **args})


def running_job(world):
    credential = owner(world, "enroll", capabilities=["code.prepare"], projects=["app"])[1]
    job = owner(world, "propose", request_key="r-1", capability="code.prepare", project="app")[1]["job"]
    assert owner(world, "approve", job=job)[0] == 200
    return credential, job


def paused(monkeypatch):
    """Pause the next transaction just after it has read the snapshot, while it holds the lock."""
    reached, release, guard = threading.Event(), threading.Event(), threading.Lock()
    real = SealedOrchestrator._restore

    def restore(self, db):
        real(self, db)
        with guard:
            first = not reached.is_set()
            reached.set()
        if first:
            assert release.wait(30)

    monkeypatch.setattr(SealedOrchestrator, "_restore", restore)
    return reached, release


def in_thread(name, action):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", action()), name=name)
    thread.start()
    return thread, out


def test_deleting_the_account_during_a_claim_brings_nothing_back(served, monkeypatch):
    credential, job = running_job(served)
    folder = served["accounts"].memory_folder("alice")
    reached, release = paused(monkeypatch)
    thread, out = in_thread("claim", lambda: as_worker(served, credential, "claim"))
    assert reached.wait(30)  # the claim holds the lock with the snapshot read
    assert served["accounts"].remove("alice")  # as `infinito-remote remove`: the folder, then the grants
    served["grants"].drop_account("alice")
    release.set()
    thread.join(30)
    status, _ = out["result"]
    assert status == 503  # the claim found its repository gone and wrote nothing
    # On Linux the folder is gone; on Windows the open lock file cannot be deleted and stays alone.
    assert not folder.exists() or sorted(p.name for p in folder.iterdir()) == ["workers.lock"]
    assert as_worker(served, credential, "claim")[0] == 401
    # The name can be used again: a new account with a new key starts an empty repository.
    key, _ = served["accounts"].create("alice", "another long testing password")
    from src.infinito3.remote_memory import SESSION
    served["session"] = served["grants"].issue(SESSION, client_id="", seconds=900, account="alice", key=key,
                                               data={"csrf": "c"})
    status, overview = owner(served)
    assert status == 200 and overview["jobs"] == [] and overview["workers"] == []


@pytest.mark.parametrize("first", ["heartbeat", "revoke"])
def test_revocation_racing_a_heartbeat(served, monkeypatch, first):
    credential, job = running_job(served)
    claimed = as_worker(served, credential, "claim")[1]["job"]
    fence = claimed["fence"]
    heartbeat = lambda: as_worker(served, credential, "heartbeat", job=job, fence=fence)  # noqa: E731
    revoke = lambda: owner(served, "revoke", worker=credential["worker"])  # noqa: E731
    reached, release = paused(monkeypatch)
    thread, out = in_thread(first, heartbeat if first == "heartbeat" else revoke)
    assert reached.wait(30)
    # The other side waits for the lock: revocation and execution transitions are serialized.
    other_thread, other = in_thread("second", revoke if first == "heartbeat" else heartbeat)
    time.sleep(0.3)
    assert "result" not in other
    release.set()
    thread.join(30)
    other_thread.join(30)
    revoked = out["result"] if first == "revoke" else other["result"]
    beat = out["result"] if first == "heartbeat" else other["result"]
    assert revoked[0] == 200
    # A heartbeat that got in first may renew the lease once; one that comes after is refused.
    assert beat[0] == (200 if first == "heartbeat" else 409)
    assert owner(served)[1]["jobs"][0]["state"] == "uncertain"
    assert as_worker(served, credential, "heartbeat", job=job, fence=fence)[0] == 401
    assert as_worker(served, credential, "report", job=job, fence=fence, outcome="completed")[0] == 401
