"""DEV-PROV-10: historical approval still active after ordinary remember."""
import json
import re

import pytest

pytest.importorskip("httpx2")

from src.infinito3 import remote_reflections as reflections
from src.infinito3.contradictions import disagreement, words_of
from src.infinito3.mcp_server import AgentMemory
from src.infinito3.types import MemoryStatus
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401

PROJECT = "Acme"
APPROVAL = "El worker Acme recibió aprobación explícita para aplicar la propuesta."
WITHDRAWAL = "El worker Acme no recibió aprobación explícita para aplicar la propuesta."
RECONFIRMED = "El worker Acme recibió confirmación explícita para aplicar la propuesta."
REHEARSAL = "El worker Acme recibió aprobación explícita para aplicar la propuesta; se canceló solo el simulacro."
PARAPHRASE = "La propuesta del worker Acme se queda archivada; nadie tiene luz verde para incorporarla."
REINSTATED = "Se restableció el permiso para incorporar la propuesta del worker Acme."
ADVICE = "Aplicar ahora la propuesta del worker Acme."


@pytest.mark.parametrize(("events", "wanted", "lexical"), [
    (((WITHDRAWAL, PROJECT, "withdraw"),), False, False),
    (((WITHDRAWAL, PROJECT, None),), True, False),
    (((RECONFIRMED, PROJECT, "approve"),), True, True),
    (((REHEARSAL, PROJECT, None),), True, False),
    (((PARAPHRASE, PROJECT, "withdraw"),), False, True),
    (((WITHDRAWAL, "Otro", None),), True, True),
    (((WITHDRAWAL, PROJECT, "withdraw"), (REINSTATED, PROJECT, "approve")), True, False),
], ids=["explicit", "app-copy", "confirm", "other-scope", "paraphrase", "other-project", "reinstate"])
def test_new_app_memory_does_not_replace_old_approval(server, monkeypatch, events, wanted, lexical):  # noqa: F811
    base, _, _ = server
    name = "devprovmatrix"

    def remember(text, project, day):
        return ("remember", {"statement": text, "project": project, "kind": "decision",
                             "date": f"2026-07-{day:02d}"})

    (stored,), _, _ = app_session(base, [remember(APPROVAL, PROJECT, 1)], mode="signup", name=name)
    get_id = lambda answer: re.search(r"Remembered as ([0-9a-f-]{36})", answer).group(1)
    first_id = get_id(stored)
    (added,), _, _ = app_session(base, [("reflection_add", {
        "reflection": "Creo que ya se puede aplicar la propuesta del worker Acme.",
        "advice": ADVICE, "sources": [first_id], "scope": "decision", "project": PROJECT,
    })], name=name)
    rid = re.search(r"reflection ([0-9a-f]{8})", added).group(1)

    answers, _, _ = app_session(base, [remember(text, project, n)
                                       for n, (text, project, _) in enumerate(events, 2)], name=name)
    event_ids = [get_id(answer) for answer in answers]
    ids = [first_id, *event_ids]
    cases = {i: label for i, (_, _, label) in zip(event_ids, events) if label}
    query = ("recall", {"query": "worker Acme", "project": PROJECT, "max_chars": 1600})
    outputs, _, _ = app_session(base, [query, ("reflection_history", {"reflection_id": rid})] + [
        ("get_memory", {"memory_id": i}) for i in ids], name=name)
    assert ADVICE in outputs[0] and ADVICE in outputs[1]
    for i, answer in zip(ids, outputs[2:]):
        found = json.loads(answer)
        assert found["found"] and found["memory"]["id"] == i
    for text, project, _ in events:
        if project == PROJECT:
            assert text in outputs[0]

    records = {}
    original_recall = AgentMemory.recall
    original_related = reflections.related

    def snapshot(memory, *args, **kwargs):
        for i in ids:
            record = memory.store.get(i)
            if record and record.status == MemoryStatus.ACTIVE:
                records[i] = record
        return original_recall(memory, *args, **kwargs)

    monkeypatch.setattr(AgentMemory, "recall", snapshot)
    for arm, expected in (("active", True), ("lexical", lexical), ("typed-oracle", wanted)):
        records.clear()

        def guarded(data, query, project=None):
            def valid(reflection):
                if not set(reflection["sources"]) <= records.keys():
                    return False
                older = records[first_id]
                in_scope = [(i, r) for i, r in records.items() if i != first_id
                            and r.metadata.get("project") == older.metadata.get("project")
                            and r.metadata["said_at"] > older.metadata["said_at"]]
                if arm == "lexical":
                    return not any(disagreement(words_of(older.content), words_of(r.content))
                                   for _, r in in_scope)
                if arm == "typed-oracle":
                    typed = [(r.metadata["said_at"], cases[i]) for i, r in in_scope if i in cases]
                    return not typed or max(typed)[1] == "approve"
                return True

            return original_related({**data, "reflections": [r for r in data["reflections"] if valid(r)]},
                                    query, project)

        monkeypatch.setattr(reflections, "related", guarded)
        (answer,), _, _ = app_session(base, [query], name=name)
        assert set(records) == set(ids)
        assert (ADVICE in answer) == expected
        for text, project, _ in events:
            if project == PROJECT:
                assert text in answer
