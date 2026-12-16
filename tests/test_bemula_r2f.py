import pytest
from scripts.bemula100_r2f_split import split, units
from scripts.bemula100_r2f_score import groups, measure, score

TEXT = "We moved, but I still teach."
P = {"turns": [TEXT], "spans": [[0, 0, len(TEXT)]]}
L = [[0, 0, 8, "REMOVE", False], [0, 8, 10, "UNCERTAIN", None],
     [0, 10, len(TEXT), "KEEP", False]]


def test_separability_is_not_accuracy():
    old, fine = units(P, False), units(P, True)
    labels = groups(P, L)
    assert measure(old, labels, None)[0] == {0}
    assert measure(fine, labels, None)[0] == set()
    good = {"We moved": .5, ", but I still teach.": .1}
    assert measure(fine, labels, good) == (set(), set(), set())
    _, missed, damaged = measure(fine, labels, {s: 1-v-.01 for s, v in good.items()})
    assert missed == {(0, 0, 8)} and damaged == {(0, 10, len(TEXT))}


def test_original_offsets_and_partial_removal():
    t = "🐈 " + TEXT + " suffix"
    cuts = split(t, 2, 2+len(TEXT))
    assert cuts == [(2, 10), (10, 2+len(TEXT))]
    assert "".join(t[a:b] for a, b in cuts) == TEXT
    assert measure(units(P, True), [[(0, len(TEXT), "REMOVE")]],
                   {"We moved": 1, ", but I still teach.": 0})[1] == {(0, 0, len(TEXT))}


def test_scores_and_partition_fail_closed():
    with pytest.raises(ValueError):
        score(P, L, {})
    with pytest.raises(ValueError):
        score(P, L, {TEXT: .4, "We moved": float("nan"), ", but I still teach.": 0})
    with pytest.raises(ValueError):
        groups(P, L[1:])
    with pytest.raises(ValueError):
        split(TEXT, 0, 1000)
