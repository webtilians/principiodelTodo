"""DEV only: bounded metadata from a W5c proposal through review and restore."""

from dataclasses import dataclass
import hashlib
import json
from uuid import uuid4

import pytest

from src.infinito3.mcp_server import AgentMemory
from src.infinito3.worker_orchestrator import Refused
from src.infinito3.worker_prepare import manifest_digest
from tests.test_worker_prepare_v3 import WORKER, adapter, world  # noqa: F401


CHECKED_AT = "2026-03-03T10:00:00Z"


def record_proposal(raw, receipt, approved, account, project):
    """Fixture-only creation, gated by the review receipt and approved manifest."""
    if receipt is None or (receipt["account"], receipt["state"]) != (account, "review"):
        return None
    if receipt["spec"]["project"] != project or approved["project"] != project:
        return None
    result = receipt["result"]
    artifact_hash = "sha256:" + hashlib.sha256(raw).hexdigest()
    if (result["outcome"], result["artifact"]) != ("completed", artifact_hash):
        return None
    bundle = json.loads(raw)
    if (bundle["job"], bundle["fence"], bundle["manifest"], bundle["base_commit"]) != (
        receipt["id"], receipt["fence"], manifest_digest(approved), approved["base_commit"]
    ):
        return None
    if receipt["spec"]["prepare_digest"] != bundle["manifest"]:
        return None
    return Ref(uuid4().hex, receipt["id"], receipt["fence"], CHECKED_AT)


@dataclass(frozen=True)
class Ref:
    opaque_id: str
    task_id: str
    attempt: int
    checked_at: str


def view(ledger, *, account, project, memory_id, live=None):
    """The trusted record binding—not the text of source—resolves the reference."""
    reference = ledger.get((account, project, memory_id))
    base = {"proposal": "unknown", "review": "unknown", "applied_by": None,
            "execution_now": None, "final_match": None}
    if not reference:
        return base
    base.update(proposal="historical", checked_at=reference.checked_at)
    if not live:
        return base
    expected = account, project, reference.task_id, reference.attempt
    supplied = live["account"], live["spec"]["project"], live["id"], live["fence"]
    if expected != supplied:
        return base
    pair = {"review": "pending", "succeeded": "accepted", "failed": "rejected"}
    if live["state"] in pair:
        base.update(proposal="receipt_available", review=pair[live["state"]])
    return base


def generate(world, engine=None, job=None):
    _, _, approved, base, initial_engine, initial_job = world
    engine = engine if engine is not None else initial_engine
    job = job if job is not None else initial_job
    copied = (*world[:4], engine, job)
    outcome, reference = adapter(copied).run(job, lambda: None)
    engine.report("alice", WORKER, job["id"], job["fence"], outcome=outcome, artifact=reference)
    receipt = engine.get("alice", job["id"])
    raw = (base.artifacts / (reference.split(":")[1] + ".json")).read_bytes()
    ref = record_proposal(raw, receipt, approved, "alice", "app")
    assert ref is not None
    return raw, receipt, ref


def bind(ref, mid="fixture-memory"):
    return {("alice", "app", mid): ref}


def projected(ledger, live=None):
    return view(ledger, account="alice", project="app", memory_id="fixture-memory", live=live)


def assert_bounded(projection):
    assert set(projection) <= {"proposal", "checked_at", "review", "applied_by",
                               "execution_now", "final_match"}
    assert projection["applied_by"] is projection["execution_now"] is projection["final_match"] is None
    encoded = json.dumps(projection)
    assert len(encoded) < 225
    assert "main.py" not in encoded and "return 2" not in encoded and "sha256:" not in encoded


@pytest.mark.parametrize("accepted,status", [(True, "accepted"), (False, "rejected")])
def test_review_changes_status_but_keeps_proposal(world, accepted, status):
    _, _, _, _, engine, job = world
    _, review, ref = generate(world)
    ledger = bind(ref)
    assert projected(ledger, review)["review"] == "pending"
    engine.verify("alice", job["id"], accepted=accepted)
    final = engine.get("alice", job["id"])
    assert final["result"] == review["result"]
    assert review["state"] == "review" and final["state"] != "review"  # #266 predicate
    after = projected(ledger, final)
    assert after["proposal"] == "receipt_available" and after["review"] == status
    assert_bounded(after)


def test_pasted_reference_in_real_free_text_is_not_authority(world, tmp_path):
    _, review, ref = generate(world)
    memory = AgentMemory(str(tmp_path / "memory.db"))
    try:
        answer = memory.remember("Se registró una propuesta de prueba.", kind="fact",
                                 project="app", source=ref.opaque_id)
        unbound = answer.split()[2].rstrip(".")
        assert ref.opaque_id in memory.get_memory(unbound)  # Existing source is free text.
        result = view(bind(ref), account="alice", project="app", memory_id=unbound, live=review)
        assert result["proposal"] == "unknown"
        assert_bounded(result)
    finally:
        memory.close()


def test_missing_receipt_and_scope_restrictions(world):
    _, _, approved, _, engine, job = world
    raw, review, ref = generate(world)
    assert record_proposal(raw, None, approved, "alice", "app") is None
    assert record_proposal(raw, review, approved, "bob", "app") is None
    with pytest.raises(Refused, match="unknown job"):
        engine.get("bob", job["id"])
    for account, project in (("bob", "app"), ("alice", "other")):
        hidden = view(bind(ref), account=account, project=project, memory_id="fixture-memory", live=review)
        assert hidden["proposal"] == "unknown" and "checked_at" not in hidden
    historic = projected(bind(ref))
    assert historic["proposal"] == "historical" and historic["review"] == "unknown"
    assert historic["checked_at"] == CHECKED_AT
    assert projected({})["proposal"] == "unknown"
    assert_bounded(historic)


def test_actual_encrypted_restore_is_historical_only(world, tmp_path):
    pytest.importorskip("cryptography")
    from src.infinito3 import remote_backup
    from src.infinito3.remote_workers_store import SealedOrchestrator

    _, _, approved, _, _, _ = world
    active = tmp_path / "cluster"
    fixed_key = bytes(32)  # synthetic local test key only
    clock = lambda: 1700000000
    sealed = SealedOrchestrator(active / "accounts" / "alice", fixed_key, "alice", clock=clock)
    sealed.register("alice", WORKER, ["code.prepare"], ["app"])
    job_id = sealed.propose("alice", approved["request_key"], "code.prepare", "app",
                            task_id=approved["task_id"], prepare_digest=manifest_digest(approved))
    sealed.approve("alice", job_id)
    job = sealed.claim("alice", WORKER, job_id=job_id)
    raw, review, ref = generate(world, sealed, job)
    assert review["state"] == "review"
    archive_dir = tmp_path / "backup"
    remote_backup.backup(active, archive_dir)
    (archive,) = archive_dir.glob("*.tar.gz")
    recovered = tmp_path / "recovered"
    remote_backup.restore(archive, recovered)
    restored = SealedOrchestrator(recovered / "accounts" / "alice", fixed_key, "alice", clock=clock)
    receipt = restored.get("alice", job_id)
    assert receipt["state"] == "uncertain" and receipt["result"] == review["result"]
    assert record_proposal(raw, receipt, approved, "alice", "app") is None
    past = projected(bind(ref), receipt)
    assert past["proposal"] == "historical" and past["review"] == "unknown"
    assert past["checked_at"] == CHECKED_AT
    assert_bounded(past)
