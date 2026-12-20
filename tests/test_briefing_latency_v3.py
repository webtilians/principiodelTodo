"""Byte-equivalence regression for the frozen briefing latency V1 fixture."""
from collections import Counter
import json
from pathlib import Path

from observatory.briefing_latency_v1 import NOW, equivalence, fixture
from src.infinito3 import mcp_server
from src.infinito3.contradictions import same_text, text_key, words_of, ignored_words, words_from_key


def test_frozen_briefing_outputs():
    path = Path(__file__).resolve().parents[1] / "observatory" / "briefing_latency_v1_baseline.json"
    expected = json.loads(path.read_text(encoding="utf-8"))["equivalence"]
    assert len(expected) == 76
    assert equivalence() == expected


def test_normalized_keys_preserve_punctuation_accents_and_values():
    texts = ("Átlas #81 entrega el 15 de noviembre.", "ATLAS #81 entrega el 15 de noviembre!",
             "Atlas #82 entrega el 20 de noviembre.",
             "Acme rechazó precio de 3.000 euros.", "Acme didn't approve the v0.6.0 version.",
             "Reunión a las 10:30.")
    for one in texts:
        for other in texts:
            assert same_text(one, other) == (text_key(one) == text_key(other))
        for names in ((), ("Atlas",), ("Acme", "ÁTLAS")):
            assert words_of(one, names) == words_from_key(text_key(one), ignored_words(names))


def test_cache_is_local_to_call_and_does_not_keep_forgotten_text(monkeypatch):
    mem = fixture(20261220, 192)
    original = mcp_server.text_key
    calls = Counter()

    def tracked(value):
        calls[value] += 1
        return original(value)

    monkeypatch.setattr(mcp_server, "text_key", tracked)
    try:
        answer = mem.briefing("morning", "Atlas", now=NOW)
        assert calls and max(calls.values()) == 1
        assert "expediente0 documentación0" in answer
        before = calls.copy()
        assert mem.briefing("morning", "Atlas", now=NOW) == answer
        assert calls == Counter({key: value * 2 for key, value in before.items()})
        mem.forget(["00000000-0000-4000-8000-000000000000"])
        changed = mem.briefing("morning", "Atlas", now=NOW)
        assert "00000000-0000-4000-8000-000000000000" not in changed
        assert changed != answer
    finally:
        mem.close()

def test_briefing_single_active_snapshot(monkeypatch):
    mem = fixture(20261221, 192)
    original = mem.store.all
    calls = []

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mem.store, "all", tracked)
    try:
        mem.briefing("week_review", "Atlas", now=NOW)
        assert len(calls) == 1
    finally:
        mem.close()
