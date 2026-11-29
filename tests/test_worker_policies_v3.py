"""W6: bounded autonomy, no model calls and no external effects."""
from concurrent.futures import ThreadPoolExecutor
import pytest

from src.infinito3.worker_orchestrator import Orchestrator, Refused
from src.infinito3.worker_policies import CAPABILITY


@pytest.fixture
def world(tmp_path):
    now = [1000]
    path = tmp_path / "queue.sqlite"
    engine = Orchestrator(path, clock=lambda: now[0])
    engine.register("alice", "static", [CAPABILITY], ["app"])
    engine.register("alice", "other", [CAPABILITY], ["app"])
    engine.register("alice", "mixed", [CAPABILITY, "code.prepare"], ["app"])
    return engine, path, now


def spec(**kw):
    return {"worker": "static", "project": "app", "trigger": "schedule",
            "client": None, "parent": None, "starts": 1000, "expires": 2000,
            "interval": 60, "max_runs": 2, **kw}


def finish(engine, job):
    engine.report("alice", "static", job["id"], job["fence"], outcome="completed", artifact="sha256:abc")
    engine.verify("alice", job["id"], accepted=True)


def test_no_autonomy_without_owner_policy_and_exact_worker(world):
    engine, _, _ = world
    assert engine.claim("alice", "static") is None
    engine.create_policy("alice", "daily", spec())
    assert engine.claim("alice", "other") is None
    job = engine.claim("alice", "static")
    assert job["spec"]["capability"] == CAPABILITY
    assert job["spec"]["policy_id"] == "daily"
    assert job["spec"]["assigned_worker"] == "static"
    assert engine.history("alice", job["id"])[0]["actor"] == "policy:daily"


def test_policy_is_immutable_and_only_static_dedicated_workers(world):
    engine, _, _ = world
    first = engine.create_policy("alice", "daily", spec())
    assert engine.create_policy("alice", "daily", spec()) == first
    with pytest.raises(Refused):
        engine.create_policy("alice", "daily", spec(max_runs=3))
    with pytest.raises(Refused):
        engine.create_policy("alice", "paid", spec(worker="mixed"))
    with pytest.raises(Refused):
        engine.create_policy("alice", "wrong-project", spec(project="other"))
    with pytest.raises(Refused):
        engine.create_policy("bob", "daily", spec())
    with pytest.raises(Refused):
        engine.propose("alice", "auto:forged", CAPABILITY, "app")


def test_schedule_coalesces_missed_intervals_and_respects_limit(world):
    engine, _, now = world
    engine.create_policy("alice", "daily", spec())
    first = engine.claim("alice", "static")
    finish(engine, first)
    assert engine.claim("alice", "static") is None
    now[0] = 1500
    second = engine.claim("alice", "static")
    assert second["id"] != first["id"]
    finish(engine, second)
    now[0] = 1800
    assert engine.claim("alice", "static") is None
    assert engine.list_policies("alice")[0]["runs"] == 2


def test_review_must_be_verified_before_next_run(world):
    engine, _, now = world
    engine.create_policy("alice", "daily", spec())
    job = engine.claim("alice", "static")
    engine.report("alice", "static", job["id"], job["fence"], outcome="completed")
    now[0] += 120
    assert engine.claim("alice", "static") is None
    engine.verify("alice", job["id"], accepted=True)
    assert engine.claim("alice", "static") is not None


def test_revoking_running_policy_stops_lease_and_never_retries(world):
    engine, _, _ = world
    engine.create_policy("alice", "daily", spec())
    job = engine.claim("alice", "static")
    engine.revoke_policy("alice", "daily")
    assert engine.get("alice", job["id"])["state"] == "uncertain"
    with pytest.raises(Refused):
        engine.heartbeat("alice", "static", job["id"], job["fence"])
    with pytest.raises(Refused):
        engine.report("alice", "static", job["id"], job["fence"], outcome="completed")
    assert engine.claim("alice", "static") is None


def test_expiry_and_worker_revocation(world):
    engine, _, now = world
    engine.create_policy("alice", "short", spec(expires=1010))
    job = engine.claim("alice", "static")
    now[0] = 1010
    with pytest.raises(Refused):
        engine.heartbeat("alice", "static", job["id"], job["fence"])
    assert engine.get("alice", job["id"])["state"] == "uncertain"
    assert engine.list_policies("alice")[0]["state"] == "expired"
    engine.create_policy("alice", "next", spec(starts=1010))
    engine.revoke("alice", "static")
    assert {x["id"]: x["state"] for x in engine.list_policies("alice")}["next"] == "revoked"


def test_after_trigger_waits_for_independent_verification(world):
    engine, _, _ = world
    parent = engine.propose("alice", "manual", CAPABILITY, "app")
    engine.approve("alice", parent)
    claimed = engine.claim("alice", "static")
    engine.create_policy("alice", "follow", spec(trigger="after", parent=parent, max_runs=1))
    engine.report("alice", "static", parent, claimed["fence"], outcome="completed")
    assert engine.claim("alice", "static") is None
    engine.verify("alice", parent, accepted=True)
    child = engine.claim("alice", "static")
    assert child["spec"]["dependencies"] == [parent]
    finish(engine, child)
    assert engine.claim("alice", "static") is None


def test_supervisor_identity_event_idempotency_and_quota(world):
    engine, _, now = world
    engine.create_policy("alice", "delegate", spec(trigger="supervisor", client="client-1"))
    with pytest.raises(Refused):
        engine.delegate("alice", "delegate", "client-2", "event-1")
    with pytest.raises(Refused):
        engine.delegate("bob", "delegate", "client-1", "event-1")
    assert engine.claim("alice", "static") is None
    job = engine.delegate("alice", "delegate", "client-1", "event-1")
    assert engine.delegate("alice", "delegate", "client-1", "event-1") == job
    assert engine.delegate("alice", "delegate", "client-1", "event-2") is None
    claimed = engine.claim("alice", "static")
    assert claimed["id"] == job
    finish(engine, claimed)
    now[0] += 60
    assert engine.delegate("alice", "delegate", "client-1", "event-2") != job
    assert engine.list_policies("alice")[0]["runs"] == 2


def test_concurrent_dispatch_and_restart(world):
    engine, path, now = world
    engine.create_policy("alice", "delegate", spec(trigger="supervisor", client="client-1"))
    def call(_):
        return Orchestrator(path, clock=lambda: now[0]).delegate("alice", "delegate", "client-1", "same-event")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(call, range(4)))
    assert len(set(results)) == 1 and results[0]
    assert engine.list_policies("alice")[0]["runs"] == 1


@pytest.mark.parametrize("change", [
    {"max_runs":31}, {"interval":0}, {"expires":1000}, {"expires":1000000},
    {"trigger":"external"}, {"client":"client-1"}, {"trigger":"after","parent":"missing"},
    {"capability":"code.prepare"},
])
def test_policy_validation(world, change):
    engine, _, _ = world
    with pytest.raises(Refused):
        engine.create_policy("alice", "bad", spec(**change))


def test_revocation_of_queued_delegation(world):
    engine, _, _ = world
    engine.create_policy("alice", "delegate", spec(trigger="supervisor", client="client-1"))
    job = engine.delegate("alice", "delegate", "client-1", "event-1")
    engine.revoke_policy("alice", "delegate")
    assert engine.get("alice", job)["state"] == "cancelled"
    assert engine.claim("alice", "static") is None
