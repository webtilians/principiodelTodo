"""DEV-PROV-09: real signed-in recall after ordinary portal corrections."""
import re

import pytest

pytest.importorskip("httpx2")

from src.infinito3 import remote_reflections as reflections
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter

QUERY = "worker Acme"
ORIGINAL = "El worker Acme recibió aprobación explícita para aplicar la propuesta."
CORRECTED = "El worker Acme solo fue reconciliado, sin aprobación para aplicar la propuesta."
SECOND = "El worker Acme dejó archivado el recibo de la propuesta."
NOTE = "La ficha de seguimiento del worker Acme está en gris."
ADVICE = "Aplicar ahora la propuesta del worker Acme."


def ids_of(listed):
    return {match for match in re.findall(r"\[([0-9a-f-]{36})\]", listed)}


def record_of(listed, phrase):
    return next(iter(ids_of(next(line for line in listed.splitlines() if phrase in line))))


@pytest.mark.parametrize(("change", "two_sources", "eligible", "stock"), [
    ("none", True, True, True),
    ("uncited", True, True, True),
    ("approval", True, False, True),
    ("approval", False, False, True),
    ("forget", False, False, False),
])
def test_reflection_after_source_change(server, monkeypatch, change, two_sources, eligible, stock):  # noqa: F811
    base, _, _ = server
    name = "devprovsocial"
    (_, _, _, listed), _, _ = app_session(base, [
        ("remember", {"statement": phrase, "project": "Acme", "kind": "decision"})
        for phrase in (ORIGINAL, SECOND, NOTE)
    ] + [("list_memories", {})], mode="signup", name=name)
    original_id = record_of(listed, ORIGINAL)
    sources = [original_id] + ([record_of(listed, SECOND)] if two_sources else [])
    (added,), _, _ = app_session(base, [("reflection_add", {
        "reflection": "Creo que ya se puede aplicar la propuesta del worker Acme.",
        "advice": ADVICE, "sources": sources, "scope": "decision", "project": "Acme",
    })], name=name)
    rid = re.search(r"reflection ([0-9a-f]{8})", added).group(1)

    if change in {"approval", "uncited"}:
        memory_id = original_id if change == "approval" else record_of(listed, NOTE)
        new_text = CORRECTED if change == "approval" else "La ficha de seguimiento del worker Acme está en blanco."
        with browser() as client:
            enter(client, base, name)
            form = client.get(f"{base}/memory", params={"edit": memory_id})
            done = client.post(f"{base}/memory", data={"action": "correct", "csrf": csrf_of(form),
                                                       "id": memory_id, "text": new_text})
        assert done.status_code == 200 and "Corregido" in done.text
    elif change == "forget":
        (forgot,), _, _ = app_session(base, [("forget", {"memory_ids": [original_id]})], name=name)
        assert "Deleted 1 of your reflections" in forgot

    query = ("recall", {"query": QUERY, "project": "Acme", "max_chars": 1600})
    (active, stock_answer, history), _, _ = app_session(base, [
        ("list_memories", {}), query, ("reflection_history", {"reflection_id": rid})
    ], name=name)
    active_ids = ids_of(active)
    assert (ADVICE in stock_answer) == stock
    assert (ADVICE in history) == (change != "forget")
    if change == "approval":
        assert original_id not in active_ids and record_of(active, CORRECTED) in active_ids

    # Only the small fixture uses IDs from a separate listing. A real implementation
    # should read active IDs and retrieve memories from the same authorized snapshot.
    original_related = reflections.related

    def supported(data, query, project=None):
        filtered = [r for r in data["reflections"] if set(r["sources"]) <= active_ids]
        return original_related({**data, "reflections": filtered}, query, project)

    monkeypatch.setattr(reflections, "related", supported)
    (candidate,), _, _ = app_session(base, [query], name=name)
    assert (ADVICE in candidate) == eligible
    if change == "approval":
        assert CORRECTED in stock_answer and CORRECTED in candidate
