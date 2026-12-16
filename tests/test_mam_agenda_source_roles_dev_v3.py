from dataclasses import replace
from itertools import permutations

from observatory.mam_agenda_source_roles_dev import DIAL_NEW, ROWS, evaluate, typed


def test_comparison_and_exact_provenance():
    out = evaluate()
    assert [sum(v[i] == v[0] for v in out.values()) for i in (1, 2, 3)] == [1, 2, 5]
    assert out["camela", 1][-1][0].role == "pending"
    assert out["pablo", 1][-1][0].source == out["pablo", 1][-1][1].source
    assert [r.source for r in out["sonseca", 3][-1]] == [DIAL_NEW]
    assert DIAL_NEW not in [r.source for r in out["sonseca", 1][-1]]


def test_conflicting_order_is_not_inferred_from_receipts():
    old, new = ROWS[-3:-1]
    unknown_order = replace(old, published=0, receipt=10)
    for ordering in permutations((unknown_order, new)):
        assert typed(ordering)[0] == "conflict"


def test_repeated_calendar_fields_cannot_outvote_pending_notice():
    camela = [r for r in ROWS if r.scope == "camela"]
    copies = [replace(camela[2], receipt=i) for i in range(2, 15)]
    assert typed(camela + copies)[0] == "pending"
