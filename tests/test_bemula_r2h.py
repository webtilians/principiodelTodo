import pytest
from scripts.bemula100_r2h_score import decode, examples, known, normalize, resolve


def test_reversal():
    a, b, both, neither = [[int(i == j) for i in range(4)] for j in range(4)]
    assert normalize(a, b) == ((True, False), (True, False))
    assert normalize(a, a) == ((True, False), (False, True))
    assert normalize(both, both) == ((True, True), (True, True))
    assert normalize(neither, neither) == ((False, False), (False, False))
    assert normalize([1, 1, 0, 0], a) == (None, None)
    with pytest.raises(ValueError):
        decode([0, 1, float("nan"), 2])


def test_fallback_is_per_child_and_unanimous():
    assert resolve([], True) == (True, True)
    assert resolve([True, True, False, True], False) == (False, True)
    assert resolve([None, True], False) == (False, True)
    assert resolve([False, False], True) == (False, False)


def test_same_label_and_mixed():
    labels = [[(0, 1, "KEEP"), (1, 2, "UNCERTAIN"), (2, 3, "REMOVE")]]
    assert known((0, 0, 0, 2, ""), labels) is False
    assert known((0, 0, 1, 3, ""), labels) is True
    assert known((0, 0, 0, 3, ""), labels) is None
    assert known((0, 0, 1, 2, ""), labels) is None
    assert len(list(examples())) == 12
