from dataclasses import replace

import pytest

from tests.test_mam_es_pair_conflicts_v3 import CTX, END, add, receipts, run, store  # noqa: F401


@pytest.mark.parametrize("a,b", [
    ("La salida del autobús será a las 17:00.", "La salida del autobús es a las 18:15."),
    ("El turno empieza a las 09:00.", "El turno empezará a las 09:30."),
    ("La cabalgata sale a las 17:00.", "La cabalgata saldrá a las 11:00."),
])
def test_numeric_hours_keep_exact_source_span_for_same_predicate(a, b, store):
    add(store, (a, b))
    result = run(store)
    assert result is not None
    assert tuple(c.memory_id for c in result.citations) == ("a", "b")
    for raw, citation in zip((a, b), result.citations, strict=True):
        assert raw[citation.value.start:citation.value.end] == citation.value.text
        assert ":" in citation.value.text
    assert run(store, ids=("b", "a")).citations == result.citations[::-1]
    assert run(store, proof=receipts((a, b), second_at=END)) is None
    assert run(store, other=replace(CTX, slot="different-occurrence")) is None


@pytest.mark.parametrize("b", [
    "El autobús sale a las 09:00.",
    "El turno sale a las 17:00.",             # Different predicate.
    "El segundo autobús sale a las 17:00.",  # Different subject.
    "El autobús sale a las 17:00 o a las 18:00.",
    "¿El autobús sale a las 17:00?",
    "El autobús previsto sale a las 17:00.",
    "El autobús que llega mañana sale a las 17:00.",
    "El autobús no sale a las 17:00.",
    "El autobús sale a las 24:00.",
    "El autobús sale a las 17:60.",
    "El autobús sale a las 17:00 UTC.",
    "El autobús sale a las 17:00; confírmalo.",
])
def test_numeric_hours_do_not_promote_ambiguous_or_different_facts(b, store):
    add(store, ("El autobús sale a las 9:00.", b))
    assert run(store) is None
