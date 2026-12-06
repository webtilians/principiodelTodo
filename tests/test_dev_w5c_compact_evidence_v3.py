"""DEV only: compact source evidence under the real authenticated lookup path."""
import hashlib
import json
import re
from uuid import UUID

import pytest

from src.infinito3 import mcp_server, memory_access
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter
from tests.test_worker_prepare_v3 import WORKER, adapter, world  # noqa: F401

PROJECT = "Dev Prueba Linterna"
TITLE = "Linterna"
PROPOSED = "El paquete verificado acredita que el worker propuso el cambio."
REVIEWED = "El historial acredita una revisión aceptada por el verificador."
RECONCILED = "El historial registra reconciliación por el propietario; no acredita revisión."
CASES = (
    ("verified", ("proposal", "verified")),
    ("reconciled", ("proposal", "reconciled")),
    ("corrected", ("proposal", "unavailable")),
    ("unbound", ("proposal", "unavailable")),
    ("separate-account", ("unavailable", "unavailable")),
)


def row_ids(text):
    return re.findall(r"(?m)^\[([a-f0-9-]{36})\] ", text)


@pytest.mark.parametrize(("scenario", "expected"), CASES, ids=[x[0] for x in CASES])
def test_one_exact_lookup_reopens_the_same_evidence(server, world, monkeypatch, scenario, expected):  # noqa: F811
    address, _, _ = server
    _, _, approved, base, engine, job = world
    jid = job["id"]
    outcome, pointer = adapter(world).run(job, lambda: None)
    engine.report("alice", WORKER, jid, job["fence"], outcome=outcome, artifact=pointer)
    if scenario == "reconciled":
        engine.cancel("alice", jid)
        engine.reconcile("alice", jid, completed=True)
    else:
        engine.verify("alice", jid, accepted=True)

    def verify_proposal():
        row = engine.get("alice", jid)
        blob = (base.artifacts / (pointer.split(":")[1] + ".json")).read_bytes()
        package = json.loads(blob)
        if (row["result"]["artifact"] == "sha256:" + hashlib.sha256(blob).hexdigest()
                and package["job"] == jid and package["base_commit"] == approved["base_commit"]
                and package["manifest"] == row["spec"]["prepare_digest"]):
            return "proposal", PROPOSED
        return "unavailable", ""

    def verify_outcome():
        event = engine.history("alice", jid)[-1]
        binding = event["actor"], event["reason"], event["state"]
        if binding == ("verifier", "verified", "succeeded"):
            return "verified", REVIEWED
        if binding == ("owner", "reconciled", "succeeded"):
            return "reconciled", RECONCILED
        return "unavailable", ""

    block = " Texto sintético para simular una nota larga en otra sesión."
    inputs = [f"{TITLE}: el worker propuso cambios." + block * 15,
              f"{TITLE}: el historial contiene un resultado de revisión." + block * 15]
    replies, _, writer = app_session(address, [("remember", {"statement": s, "project": PROJECT,
        "kind": "fact", "source": "Exportación de agenda", "date": f"2026-03-0{n}"})
        for n, s in enumerate(inputs, 3)], mode="signup")
    first, second = [reply.split()[2].rstrip(".") for reply in replies]
    resolvers = {first: verify_proposal}
    if scenario != "unbound":
        resolvers[second] = verify_outcome

    recall = ("recall", {"query": f"{TITLE} propuesta resultado revisión", "project": PROJECT,
                         "limit": 2, "max_chars": 1000})
    (initial,), _, _ = app_session(address, [recall], storage=writer)
    ids = row_ids(initial)
    assert ids == [first, second]
    if scenario == "corrected":
        with browser() as client:
            enter(client, address, "ana")
            form = client.get(f"{address}/memory", params={"edit": second})
            done = client.post(f"{address}/memory", data={"action": "correct", "csrf": csrf_of(form),
                "id": second, "text": f"{TITLE}: no consta ninguna revisión."})
            assert done.status_code == 200 and "Corregido" in done.text

    if scenario == "separate-account":
        _, _, reader = app_session(address, [], mode="signup", name="bea")
        name = "bea"
    else:
        _, _, reader = app_session(address, [])
        name = "ana"
    assert reader is not writer

    full_steps = [("get_memory", {"memory_id": i}) for i in ids]
    full, _, _ = app_session(address, full_steps, storage=reader, name=name)

    def citation(i, found):
        operation = resolvers.get(i) if found else None
        kind, quote = operation() if operation else ("unavailable", "")
        return [i, kind, quote]

    baseline = [citation(i, json.loads(raw)["found"]) for i, raw in zip(ids, full)]
    if scenario == "unbound":
        assert json.loads(full[1])["memory"]["source"] == "Exportación de agenda"
    if scenario in {"corrected", "separate-account"}:
        assert json.loads(full[1])["found"] is False

    original = mcp_server.AgentMemory.get_memory

    def compact(memory, selector):
        if not selector.startswith("["):
            return original(memory, selector)
        asked = json.loads(selector)
        assert 1 <= len(asked) <= 2 and all(str(UUID(i)) == i for i in asked)
        # Stock exact lookup enforces active records; no raw source consulted before that.
        return json.dumps([citation(i, json.loads(memory_access.get_memory(memory.store, i))["found"])
                           for i in asked], ensure_ascii=False, separators=(",", ":"))

    monkeypatch.setattr(mcp_server.AgentMemory, "get_memory", compact)
    (short,), _, _ = app_session(address, [("get_memory", {"memory_id": json.dumps(ids)})],
                                 storage=reader, name=name)
    opened = json.loads(short)
    assert opened == baseline and tuple(row[1] for row in opened) == expected
    assert len(short) <= 600 and len(initial) + len(short) < len(initial) + sum(map(len, full))
    assert all(len(row[2].split()) <= 45 for row in opened)
    print(f"{scenario}: recall {len(initial)}, full {sum(map(len, full))}, compact {len(short)}")
