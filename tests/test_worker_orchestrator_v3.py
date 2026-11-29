"""Worker orchestration contract tests, no real executable or credentials."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from cognition.worker_orchestrator import Orchestrator, Refused


@pytest.fixture
def world(tmp_path):
    now = [1000]
    path = tmp_path / "workers.sqlite"
    engine = Orchestrator(path, clock=lambda: now[0])
    engine.register("alice", "coder", ["code.prepare", "code.test"], ["app"])
    engine.register("alice", "reviewer", ["code.review"], ["app"])
    return engine, path, now


def job(engine, key="request-1", **kw):
    return engine.propose("alice", key, kw.pop("capability", "code.prepare"),
                          kw.pop("project", "app"), **kw)


def test_proposed_jobs_wait_for_owner_and_capabilities(world):
    engine, _, _ = world
    identifier = job(engine)
    assert engine.claim("alice", "coder") is None
    engine.approve("alice", identifier)
    assert engine.claim("alice", "reviewer") is None
    assert engine.claim("alice", "coder")["id"] == identifier
    assert engine.claim("alice", "coder") is None
    assert [e["state"] for e in engine.history("alice", identifier)] == ["proposed", "queued", "running"]


def test_idempotency_and_immutable_spec(world):
    engine, _, _ = world
    first = job(engine)
    assert job(engine) == first
    with pytest.raises(Refused, match="conflicts"):
        job(engine, priority=9)
    with pytest.raises(Refused):
        job(engine, "arbitrary", capability="shell.exec")
    with pytest.raises(Refused):
        job(engine, "dep", dependencies=[first, first])


def test_account_and_project_isolation(world):
    engine, _, _ = world
    first = job(engine)
    other = engine.propose("bob", "request-1", "code.prepare", "app")
    assert other != first
    engine.register("bob", "coder", ["code.prepare"], ["app"])
    engine.approve("alice", first)
    assert engine.claim("bob", "coder") is None
    with pytest.raises(Refused, match="unknown job"):
        engine.get("bob", first)
    with pytest.raises(Refused):
        engine.propose("bob", "cross", "code.prepare", "app", trigger="after", dependencies=[first])
    unrelated = job(engine, "different-project", project="other")
    engine.approve("alice", unrelated)
    assert engine.claim("alice", "coder")["id"] == first
    assert engine.get("alice", unrelated)["state"] == "queued"


def test_schedule_and_priority(world):
    engine, _, now = world
    scheduled = job(engine, "later", trigger="schedule", not_before=1010, priority=9)
    low = job(engine, "low", priority=1)
    high = job(engine, "high", priority=8)
    for identifier in (scheduled, low, high):
        engine.approve("alice", identifier)
    assert engine.claim("alice", "coder")["id"] == high
    engine.report("alice", "coder", high, 1, outcome="completed", artifact="commit-abc")
    assert engine.claim("alice", "coder")["id"] == low
    engine.report("alice", "coder", low, 1, outcome="completed")
    assert engine.claim("alice", "coder") is None
    now[0] = 1010
    assert engine.claim("alice", "coder")["id"] == scheduled


def test_dependency_requires_independent_verification(world):
    engine, _, _ = world
    parent = job(engine)
    child = job(engine, "review", capability="code.review", trigger="after", dependencies=[parent])
    for identifier in (parent, child):
        engine.approve("alice", identifier)
    engine.claim("alice", "coder")
    engine.report("alice", "coder", parent, 1, outcome="completed", artifact="commit-abc")
    assert engine.claim("alice", "reviewer") is None
    engine.verify("alice", parent, accepted=True)
    assert engine.claim("alice", "reviewer")["id"] == child


def test_supervisor_trigger_does_not_self_authorize(world):
    engine, _, _ = world
    identifier = job(engine, trigger="supervisor")
    assert engine.get("alice", identifier)["state"] == "proposed"
    assert engine.claim("alice", "coder") is None


def test_lease_expiry_persists_and_never_automatically_retries(world):
    engine, path, now = world
    first = job(engine)
    second = job(engine, "next")
    engine.approve("alice", first)
    engine.claim("alice", "coder", 10)
    engine.approve("alice", second)
    now[0] += 10
    restarted = Orchestrator(path, clock=lambda: now[0])
    assert restarted.get("alice", first)["state"] == "uncertain"
    assert restarted.claim("alice", "coder") is None
    with pytest.raises(Refused, match="stale"):
        restarted.report("alice", "coder", first, 1, outcome="completed")
    restarted.reconcile("alice", first, completed=False)
    assert restarted.get("alice", first)["state"] == "failed"
    assert restarted.claim("alice", "coder")["id"] == second


def test_heartbeat_and_wrong_fence(world):
    engine, _, now = world
    identifier = job(engine)
    engine.approve("alice", identifier)
    engine.claim("alice", "coder", 10)
    with pytest.raises(Refused):
        engine.heartbeat("alice", "reviewer", identifier, 1)
    with pytest.raises(Refused):
        engine.heartbeat("alice", "coder", identifier, 2)
    now[0] += 5
    assert engine.heartbeat("alice", "coder", identifier, 1, 10) == 1015
    now[0] = 1010
    assert engine.get("alice", identifier)["state"] == "running"
    now[0] = 1015
    assert engine.get("alice", identifier)["state"] == "uncertain"


def test_report_is_idempotent_but_not_verification(world):
    engine, _, _ = world
    identifier = job(engine)
    engine.approve("alice", identifier)
    engine.claim("alice", "coder")
    first = engine.report("alice", "coder", identifier, 1, outcome="completed", artifact="abc")
    assert first["state"] == "review"
    assert engine.report("alice", "coder", identifier, 1, outcome="completed", artifact="abc") == first
    with pytest.raises(Refused):
        engine.report("alice", "coder", identifier, 1, outcome="completed", artifact="different")
    engine.verify("alice", identifier, accepted=True)
    assert engine.get("alice", identifier)["state"] == "succeeded"


def test_cancel_and_revoke_never_release_ambiguous_effect(world):
    engine, _, _ = world
    first = job(engine)
    engine.approve("alice", first)
    engine.claim("alice", "coder")
    engine.cancel("alice", first)
    assert engine.get("alice", first)["state"] == "uncertain"
    with pytest.raises(Refused):
        engine.heartbeat("alice", "coder", first, 1)
    engine.reconcile("alice", first, completed=False)
    second = job(engine, "two")
    engine.approve("alice", second)
    engine.claim("alice", "coder")
    engine.revoke("alice", "coder")
    assert engine.get("alice", second)["state"] == "uncertain"
    with pytest.raises(Refused):
        engine.claim("alice", "coder")
    with pytest.raises(Refused):
        engine.register("alice", "coder", ["code.prepare"], ["app"])


def test_concurrent_claims_only_one_wins(world):
    engine, path, now = world
    engine.register("alice", "coder2", ["code.prepare"], ["app"])
    identifier = job(engine)
    engine.approve("alice", identifier)

    def claim(worker):
        return Orchestrator(path, clock=lambda: now[0]).claim("alice", worker)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ["coder", "coder2"]))
    assert [x["id"] for x in results if x] == [identifier]
    assert sum(e["state"] == "running" for e in engine.history("alice", identifier)) == 1


def test_failed_parent_never_releases_child(world):
    engine, _, _ = world
    first = job(engine)
    second = job(engine, "dependent", trigger="after", dependencies=[first])
    engine.approve("alice", first)
    engine.approve("alice", second)
    engine.claim("alice", "coder")
    engine.report("alice", "coder", first, 1, outcome="failed")
    with pytest.raises(Refused):
        engine.verify("alice", first, accepted=True)
    engine.verify("alice", first, accepted=False)
    assert engine.claim("alice", "coder") is None
    engine.cancel("alice", second)
    assert engine.get("alice", second)["state"] == "cancelled"
