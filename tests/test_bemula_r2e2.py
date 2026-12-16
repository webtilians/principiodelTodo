import pytest
from scripts.bemula100_r2e2 import errors, reconcile, validate, audit

P = {"spans": [[0, 0, 8]]}
A = [[0, 0, 4, "REMOVE", False, "target"], [0, 4, 8, "KEEP", False, "independent"]]
B = [[0, 0, 5, "REMOVE", False, "target"], [0, 5, 8, "KEEP", False, "independent"]]


def test_split_boundaries_do_not_force_false_consensus():
    labels, disputes = reconcile(P, A, B)
    assert len(disputes) == 1
    assert labels == [[0, 0, 4, "REMOVE", False], [0, 4, 5, "UNCERTAIN", None],
                      [0, 5, 8, "KEEP", False]]
    assert errors(labels, {(0, 0, 5)}) == (0, 0)
    assert errors(labels, {(0, 0, 3), (0, 7, 8)}) == (1, 1)
    assert errors(labels, {(0, 0, 8)}) == (0, 1)


@pytest.mark.parametrize("bad", [[], A[:1], A[::-1], B[:1]+A[1:], A+B,
                                 [[0, 0, 8, "REMOVE", 1, "test"]],
                                 [[0, 0, 8, "KEEP", False, " "]]])
def test_bad_partition(bad):
    with pytest.raises(ValueError):
        validate(P, bad)


def test_supersession_disagreement_and_lock():
    labels, disputes = reconcile(P, A, [A[0], [0, 4, 8, "KEEP", True, "old"]])
    assert labels[-1][3] == "UNCERTAIN" and disputes
    with pytest.raises(ValueError, match="label drift"):
        audit(None, {}, None, "invalid")
