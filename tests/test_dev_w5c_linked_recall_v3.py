"""DEV only: exercise real local authenticated MCP and two separately opened sources."""

import hashlib
import json
import re
from uuid import uuid4

import pytest

from src.infinito3 import mcp_server, memory_access
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_worker_prepare_v3 import WORKER, adapter, world  # noqa: F401


PROJECT = "Dev Evidencia"
QUERY = "Fanal propuesta del worker intervención revisión aprobada"
LIMIT = 1000


def memory_ids(text):
    return re.findall(r"(?m)^\[([^\]\n]+)\] ", text)


def test_open_scoped_evidence_after_live_remote_fit(server, world, monkeypatch):
    address, _, _ = server
    _, _, approved, base, engine, job = world
    outcome, pointer = adapter(world).run(job, lambda: None)
    engine.report("alice", WORKER, job["id"], job["fence"], outcome=outcome, artifact=pointer)
    report = engine.get("alice", job["id"])
    payload = (base.artifacts / (pointer.split(":")[1] + ".json")).read_bytes()
    package = json.loads(payload)
    assert package["job"] == job["id"] and package["manifest"] == report["spec"]["prepare_digest"]
    assert package["base_commit"] == approved["base_commit"]
    assert report["result"]["artifact"] == "sha256:" + hashlib.sha256(payload).hexdigest()
    engine.verify("alice", job["id"], accepted=True)
    decision = engine.history("alice", job["id"])[-1]
    assert (decision["actor"], decision["reason"], decision["state"]) == ("verifier", "verified", "succeeded")

    filler = " Contexto inventado del caso, sin nueva evidencia para la atribución."
    statements = [
        "Fanal: el worker presentó una propuesta." + filler * 13,
        "Fanal: consta una revisión de la propuesta del worker." + filler * 13,
    ]
    writes = [("remember", {"statement": s, "project": PROJECT, "kind": "fact", "date": f"2026-03-0{i}"})
              for i, s in enumerate(statements, start=3)]
    replies, _, writer = app_session(address, writes, mode="signup")
    assert all(reply.startswith("Remembered as ") for reply in replies)
    ids = [reply.split()[2].rstrip(".") for reply in replies]
    refs = {item: uuid4().hex for item in ids}

    # The existing auth/store/exact/trim paths are untouched. Only the DEV
    # fixture supplies a private, source-free binding for these two known IDs.
    before, exact_before = mcp_server._line, memory_access._record
    placement = "tail"

    def line(record, cut=None):
        text = before(record, cut)
        if record.id not in refs:
            return text
        label = f"(evidence_ref: {refs[record.id]})"
        if placement == "tail":
            return f"{text} {label}"
        key, rest = text.split("] ", 1)
        return f"{key}] {label} {rest}"

    def exact_record(record):
        row = exact_before(record)
        if record.id in refs:
            row["evidence_ref"] = refs[record.id]
        return row

    monkeypatch.setattr(mcp_server, "_line", line)
    monkeypatch.setattr(memory_access, "_record", exact_record)

    recall = ("recall", {"query": QUERY, "project": PROJECT, "limit": 2, "max_chars": LIMIT})
    (trailing,), _, _ = app_session(address, [recall], storage=writer)
    placement = "head"
    (leading,), _, _ = app_session(address, [recall], storage=writer)
    assert memory_ids(trailing) == memory_ids(leading) == ids
    assert len(trailing) <= LIMIT and len(leading) <= LIMIT
    assert not any(ref in trailing for ref in refs.values())
    assert all(ref in leading for ref in refs.values())

    # Don't count refs as opened until independently fetched and verified.
    exact_steps = [("get_memory", {"memory_id": item}) for item in memory_ids(trailing)]
    exacts, _, reader = app_session(address, exact_steps)
    assert reader is not writer and len(exacts) == 2
    assert sum(map(len, exacts)) > LIMIT  # second pass is an explicit cost
    citations = {}
    local_readers = {
        refs[ids[0]]: lambda: (
            "El informe original y su paquete coinciden; el trabajo propuso el cambio."
            if report["result"]["artifact"] == "sha256:" + hashlib.sha256(payload).hexdigest()
            else None
        ),
        refs[ids[1]]: lambda: (
            "El historial registra una revisión aceptada por el verificador."
            if (decision["actor"], decision["reason"], decision["state"])
            == ("verifier", "verified", "succeeded") else None
        ),
    }
    for raw, item_id in zip(exacts, ids):
        found = json.loads(raw)
        assert found["found"] and found["memory"]["id"] == item_id
        reference = found["memory"]["evidence_ref"]
        fact = local_readers[reference]()
        assert fact is not None
        citations[reference] = fact
    assert len(citations) == 2
    assert all(len(quote.split()) <= 45 for quote in citations.values())
    assert all("main.py" not in quote and "return 2" not in quote for quote in citations.values())

    others, _, _ = app_session(address, exact_steps, mode="signup", name="bea")
    assert all(json.loads(value)["found"] is False for value in others)
    assert all(ref not in value for ref in refs.values() for value in others)
