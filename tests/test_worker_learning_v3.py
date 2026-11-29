"""W7: verified observations, conservative advice and account isolation."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.infinito3.worker_orchestrator import Orchestrator, Refused
from src.infinito3.worker_learning import WINDOW_SECONDS


@pytest.fixture
def world(tmp_path):
    now = [10000000]
    path = tmp_path / "queue.sqlite"
    engine = Orchestrator(path, clock=lambda: now[0])
    for worker in ("alpha", "beta", "new"):
        engine.register("alice", worker, ["code.review"], ["app", "other"])
    engine.register("alice", "static", ["code.static_review"], ["app"])
    engine.register("bob", "alpha", ["code.review"], ["app"])
    return engine, now, path


def execute(world, worker, key, *, accepted=True, account="alice", project="app",
            capability="code.review", feedback=None, seconds=5):
    engine, now, _ = world
    job = engine.propose(account, key, capability, project)
    engine.approve(account, job)
    claimed = engine.claim(account, worker, job_id=job)
    assert claimed["id"] == job
    now[0] += seconds
    engine.report(account, worker, job, claimed["fence"], outcome="completed", artifact="sha256:abc")
    engine.verify(account, job, accepted=accepted)
    if feedback is not None:
        engine.record_feedback(account, job, **feedback)
    return job


def candidates(result):
    return {x["worker"]: x for x in result["candidates"]}


def test_cold_start_does_not_recommend(world):
    engine, _, _ = world
    result = engine.recommend("alice", "app", "code.review")
    assert result["recommendation"] is None and result["advisory_only"]
    assert set(candidates(result)) == {"alpha", "beta", "new"}
    assert candidates(result)["alpha"]["acceptance_rate"] is None


def test_verified_results_and_conservative_recommendation(world):
    engine, _, _ = world
    for i in range(6):
        execute(world, "alpha", "a" + str(i), accepted=True)
        execute(world, "beta", "b" + str(i), accepted=i < 3)
    execute(world, "new", "n1")
    result = engine.recommend("alice", "app", "code.review")
    rows = candidates(result)
    assert result["recommendation"] == "alpha"
    assert rows["alpha"]["verified"] == 6 and rows["alpha"]["accepted"] == 6
    assert rows["beta"]["rejected"] == 3
    assert rows["alpha"]["wilson_lower"] > rows["beta"]["wilson_lower"]
    assert rows["new"]["acceptance_rate"] == 1 and not rows["new"]["sufficient_evidence"]
    assert rows["alpha"]["mean_execution_seconds"] == 5
    # Read-only advice does not assign or create jobs.
    assert engine.claim("alice", "alpha") is None


def test_report_is_not_evidence_and_reconciled_results_excluded(world):
    engine, now, _ = world
    job = engine.propose("alice", "not-verified", "code.review", "app")
    engine.approve("alice", job)
    claimed = engine.claim("alice", "alpha")
    engine.report("alice", "alpha", job, claimed["fence"], outcome="completed")
    assert candidates(engine.recommend("alice", "app", "code.review"))["alpha"]["verified"] == 0
    with pytest.raises(Refused):
        engine.record_feedback("alice", job, model="claude", cost_cents=5)
    engine.verify("alice", job, accepted=True)
    assert candidates(engine.recommend("alice", "app", "code.review"))["alpha"]["verified"] == 1
    lost = engine.propose("alice", "lost", "code.review", "app")
    engine.approve("alice", lost)
    engine.claim("alice", "alpha", job_id=lost)
    now[0] += 31
    engine.reconcile("alice", lost, completed=True)
    assert candidates(engine.recommend("alice", "app", "code.review"))["alpha"]["verified"] == 1
    with pytest.raises(Refused):
        engine.record_feedback("alice", lost)


def test_owner_feedback_model_cost_and_failure_reason(world):
    engine, _, _ = world
    accepted = execute(world, "alpha", "success",
                       feedback={"model":"claude", "cost_cents":12, "reason":"none"})
    execute(world, "alpha", "reject", accepted=False,
            feedback={"model":"claude", "cost_cents":8, "reason":"requirements"})
    execute(world, "alpha", "missing")
    result = engine.recommend("alice", "app", "code.review")
    alpha = candidates(result)["alpha"]
    assert alpha["verified"] == 3 and alpha["cost_samples"] == 2
    assert alpha["mean_attested_cost_cents"] == 10
    assert alpha["feedback_reasons"] == {"requirements":1}
    assert result["model_observations"][0]["verified"] == 2
    assert engine.record_feedback("alice", accepted, model="claude", cost_cents=12)["cost_cents"] == 12
    with pytest.raises(Refused):
        engine.record_feedback("alice", accepted, model="claude", cost_cents=99)
    with pytest.raises(Refused):
        engine.record_feedback("bob", accepted, model="claude")


@pytest.mark.parametrize("extra", [
    {"model":"claude"}, {"cost_cents":1}, {"reason":"incorrect"},
    {"cost_cents":True}, {"cost_cents":-1},
])
def test_static_feedback_cannot_claim_paid_model(world, extra):
    engine, _, _ = world
    job = execute(world, "static", "static-job", capability="code.static_review")
    with pytest.raises(Refused):
        engine.record_feedback("alice", job, **extra)


def test_project_account_capability_scope(world):
    engine, _, _ = world
    execute(world, "alpha", "a1", account="bob")
    execute(world, "alpha", "a2", project="other")
    execute(world, "static", "a3", capability="code.static_review")
    assert candidates(engine.recommend("alice", "app", "code.review"))["alpha"]["verified"] == 0
    assert candidates(engine.recommend("bob", "app", "code.review"))["alpha"]["verified"] == 1
    assert candidates(engine.recommend("alice", "other", "code.review"))["alpha"]["verified"] == 1


def test_revoked_busy_stale_and_expired_evidence(world):
    engine, now, _ = world
    for i in range(5):
        execute(world, "alpha", "a"+str(i))
    assert engine.recommend("alice", "app", "code.review")["recommendation"] == "alpha"
    job = engine.propose("alice", "busy", "code.review", "app")
    engine.approve("alice", job)
    claimed = engine.claim("alice", "alpha", job_id=job)
    assert engine.recommend("alice", "app", "code.review")["recommendation"] is None
    engine.report("alice", "alpha", job, claimed["fence"], outcome="completed")
    engine.verify("alice", job, accepted=True)
    now[0] += 120
    assert engine.recommend("alice", "app", "code.review")["recommendation"] is None
    engine.claim("alice", "alpha")
    assert engine.recommend("alice", "app", "code.review")["recommendation"] == "alpha"
    now[0] += WINDOW_SECONDS + 1
    engine.claim("alice", "alpha")
    assert candidates(engine.recommend("alice", "app", "code.review"))["alpha"]["verified"] == 0
    engine.revoke("alice", "alpha")
    assert "alpha" not in candidates(engine.recommend("alice", "app", "code.review"))


def test_feedback_and_observations_persist_without_double_counting(world):
    engine, now, path = world
    job = execute(world, "alpha", "one")
    def add(_):
        return Orchestrator(path, clock=lambda: now[0]).record_feedback("alice", job,
                          model="claude", cost_cents=2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(add, range(3)))
    assert all(row == rows[0] for row in rows)
    restored = Orchestrator(path, clock=lambda: now[0])
    row = candidates(restored.recommend("alice", "app", "code.review"))["alpha"]
    assert row["verified"] == 1 and row["cost_samples"] == 1
