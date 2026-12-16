import pytest
from scripts.bemula100_r2g import evidence, prompts
from scripts.bemula100_r2g_score import decisions, pairs


def test_quote_must_be_contiguous_unique_and_local():
    assert evidence("red red", "red", 5) is None
    assert evidence("aaa", "aa", 5) is None
    assert evidence("red.", ".", 5) is None
    assert evidence("red", "blue", 5) is None
    assert evidence("a red car", " red ", 5) == [7, 10]


def test_sibling_swap_and_wrong_quote():
    packet = {"turns": ["xxI left, but we stayed.yy"], "spans": [(0, 2, 24)]}
    one, two = list(prompts(packet, "I left"))
    assert one[2][0] == two[2][0]
    assert one[2][2].splitlines()[0] == two[2][2].splitlines()[0]
    assert one[2][2] != two[2][2]
    rows = [[list(p[0]), [1, 0, 1], "left"] for p in (one, two)]
    arms, spans = decisions(packet, rows)
    assert spans == [[[0, 0, 2, 8], [4, 8]]]
    labels = [[(2, 8, "REMOVE"), (8, 24, "KEEP")]]
    assert pairs(arms["verified"], labels) == ([1, 0, 0, 0], {0}, {0})
    assert pairs(arms["context"], labels)[0] == [0, 0, 1, 0]
    assert pairs(arms["isolated"], labels)[0] == [0, 0, 0, 1]
    with pytest.raises(ValueError):
        decisions(packet, rows[::-1])


def test_ambiguous_children_do_not_earn_pair_credit():
    labels = [[(0, 2, "KEEP"), (2, 4, "REMOVE"), (4, 6, "UNCERTAIN")]]
    parts = [(0, 0, 0, 3, False), (0, 0, 3, 5, True), (0, 0, 5, 6, False)]
    assert pairs(parts, labels) == ([0]*4, set(), set())
