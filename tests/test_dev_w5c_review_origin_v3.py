"""DEV only: four real terminal transitions and conservative citation assembly."""

import hashlib

import pytest

from tests.test_worker_prepare_v3 import WORKER, adapter, world  # noqa: F401


UNKNOWN = "unknown"
REVIEW = {"review": "pending", "succeeded": "accepted", "failed": "rejected"}
CASES = (
    ("pending", "pending", True, None, False),
    ("accept", "accepted", True, "verified", False),
    ("reject", "rejected", True, "verified", False),
    ("cancel", UNKNOWN, True, None, False),
    ("reconcile-done", UNKNOWN, True, "reconciled", True),
    ("reconcile-not-done", UNKNOWN, True, "reconciled", True),
    ("missing-history", UNKNOWN, True, None, True),
    ("no-report", UNKNOWN, False, None, False),
)


def project(row, history, proof):
    if not proof:
        return UNKNOWN, None, ()
    quotes = ["El informe original contiene una propuesta del worker cuyo paquete se cotejó."]
    status = UNKNOWN
    kind = None
    final = history[-1] if history else None
    if row and final and final["state"] == row["state"]:
        provenance = final["actor"], final["reason"]
        if row["state"] == "review" and provenance == (row["worker"], "reported"):
            status = "pending"
        if row["state"] in {"succeeded", "failed"}:
            if provenance == ("verifier", "verified"):
                status = REVIEW[row["state"]]
                kind = "verified"
                quotes.append(f"El historial registra revisión del verificador: {status}.")
            elif provenance == ("owner", "reconciled"):
                kind = "reconciled"
                quotes.append("El historial registra reconciliación por el propietario; no acredita revisión.")
    return status, kind, tuple(quotes)


@pytest.mark.parametrize("name,expected,has_proposal,decision,false_baseline", CASES,
                         ids=[row[0] for row in CASES])
def test_review_requires_actual_transition(world, name, expected, has_proposal, decision, false_baseline):
    _, _, _, base, engine, job = world
    jid = job["id"]
    proof = False
    if name != "no-report":
        outcome, pointer = adapter(world).run(job, lambda: None)
        engine.report("alice", WORKER, jid, job["fence"], outcome=outcome, artifact=pointer)
        independent = engine.get("alice", jid)
        original = (base.artifacts / (pointer.split(":")[1] + ".json")).read_bytes()
        proof = (independent["result"]["artifact"] == "sha256:" + hashlib.sha256(original).hexdigest()
                 and independent["id"] == jid and independent["state"] == "review")
    if name in {"accept", "reject", "missing-history"}:
        engine.verify("alice", jid, accepted=name != "reject")
    if name in {"cancel", "reconcile-done", "reconcile-not-done"}:
        engine.cancel("alice", jid)
    if name.startswith("reconcile-"):
        engine.reconcile("alice", jid, completed=name == "reconcile-done")

    receipt = engine.get("alice", jid)
    real_events = engine.history("alice", jid)
    assert proof is has_proposal
    if name == "no-report":
        assert receipt["result"] is None
    else:
        assert receipt["result"] == independent["result"]

    assert (REVIEW.get(receipt["state"], UNKNOWN) != expected) is false_baseline
    supplied_events = () if name == "missing-history" else real_events
    status, actual_decision, quotes = project(receipt, supplied_events, proof)
    assert (status, actual_decision) == (expected, decision)
    assert len(quotes) == (int(has_proposal) + int(decision is not None))
    assert len(quotes) <= 2 and all(len(quote.split()) <= 45 for quote in quotes)
    assert all("main.py" not in quote and "return 2" not in quote for quote in quotes)
