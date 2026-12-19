"""The cognitive engine's associations through the server: reported by the engine, brought by every app's recall,
taken away by forgetting and by the server's switch (docs/DOT_ASSOCIATIONS_PROTOCOL_2026-12-19.md)."""
import json
import re

import pytest

from src.infinito3.mcp_server import LINKED_HEADER
from tests.test_dot_associations_v3 import cycle, join

httpx2 = pytest.importorskip("httpx2")
from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401


def ids_of(listed):
    return {line.split('"')[1].split()[0]: re.search(r"\[([0-9a-f-]{36})\]", line).group(1)
            for line in listed.splitlines() if line.startswith("[")}


def test_an_association_reported_by_the_engine_reaches_recall_until_forgotten(server, monkeypatch):  # noqa: F811
    base, _, _ = server
    steps = [("remember", {"statement": "Salimos en bicicleta por los Almendrales el sábado."}),
             ("remember", {"statement": "Pinché la rueda trasera y no llevaba cámara de repuesto."}),
             ("remember", {"statement": "La reunión con Nacho es el martes por la tarde."}),
             ("list_memories", {})]
    (*_, listed), _, _ = app_session(base, steps, mode="signup", name="lola")
    i = ids_of(listed)
    joined = cycle("dot-cycle-1", [join([i["Salimos"], i["Pinché"]], "El pinchazo fue en esa salida.")])
    steps = [("cognition_report", {"review": joined}),
             ("recall", {"query": "bicicleta Almendrales", "limit": 1})]
    (reported, recalled), _, _ = app_session(base, steps, name="lola")
    assert "Associations: 1 kept for recall, 0 removed, 0 without a statement not kept; 1 in all." in reported
    selected, linked = recalled.split(LINKED_HEADER)
    assert "Almendrales" in selected and "Pinché la rueda" in linked and "El pinchazo fue en esa salida." in linked

    monkeypatch.setenv("INFINITO_ASSOCIATIONS", "off")
    (off,), _, _ = app_session(base, [("recall", {"query": "bicicleta Almendrales", "limit": 1})], name="lola")
    assert LINKED_HEADER not in off and "Almendrales" in off
    monkeypatch.delenv("INFINITO_ASSOCIATIONS")

    steps = [("forget", {"memory_ids": [i["Pinché"]]}), ("recall", {"query": "bicicleta Almendrales", "limit": 1}),
             ("cognition_follow_ups", {})]
    (_, after, followed), _, _ = app_session(base, steps, name="lola")
    assert LINKED_HEADER not in after and json.loads(followed)["associations"] == 0
