from dataclasses import replace

import pytest

from tests.test_mam_es_pair_conflicts_v3 import CTX, END, add, receipts, run, store  # noqa: F401


@pytest.mark.parametrize("old,new", [
    ("La actuación de Ana Pérez es el 3 de abril.", "Ana Pérez actúa el 4 de abril."),
    ("El farol se representa el 20 de mayo.", "La nueva función de El farol será el 21 de mayo."),
    ("La fecha límite de la convocatoria es el 20 de mayo de 2026.",
     "La fecha límite de la convocatoria será el 21 de mayo de 2026."),
])
def test_same_event_calendar_dates_compare_without_rewriting_citations(old, new, store):
    add(store, (old, new))
    ctx = replace(CTX, field="date")
    result = run(store, ctx)
    assert result is not None
    assert tuple(c.memory_id for c in result.citations) == ("a", "b")
    for raw, citation in zip((old, new), result.citations, strict=True):
        assert raw[citation.value.start:citation.value.end] == citation.value.text
    assert run(store, ctx, ids=("b", "a")).citations == result.citations[::-1]
    assert run(store, ctx, proof=receipts((old, new), second_at=END)) is None
    assert run(store, ctx, other=replace(ctx, field="hour")) is None
    assert run(store, ctx, other=replace(ctx, slot="b-another-show")) is None


@pytest.mark.parametrize("other", [
    "Ana Pérez actúa el 03 de abril.",
    "Sara Pérez actúa el 4 de abril.",
    "Ana Pérez actúa el 31 de abril.",
    "Ana Pérez actúa el 4 de abril de 2026.",
    "Ana Pérez actúa el 4 de abril si no llueve.",
    "Ana Pérez actúa el 4 o el 5 de abril.",
    "Quizás Ana Pérez actúa el 4 de abril.",
    "La nueva función de Ana Pérez será el 4 de abril.",
])
def test_date_comparison_abstains_for_same_date_different_claim_or_ambiguous_value(other, store):
    add(store, ("La actuación de Ana Pérez es el 3 de abril.", other))
    assert run(store, replace(CTX, field="date")) is None
