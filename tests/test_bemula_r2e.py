import pytest

from scripts.bemula100_r2e import CHECKS, evaluate, replay


def test_promotion_requires_full_removal_and_no_collateral_damage():
    rows = [("", False, "")] * 38
    target, skills, logistics = [q for _, q, _ in CHECKS["0069"]]
    rows[12] = (skills, False, "")
    rows[37] = (target + " and " + logistics, False, "")
    good = {(37, 0, len(target))}
    assert evaluate("0069", rows, good) == (0, 1, [])
    assert evaluate("0069", rows, {(37, 0, len(target)-1)})[2] == ["miss:37"]
    assert evaluate("0069", rows, good | {(12, 0, 1)})[2] == ["damage:12"]
    assert evaluate("0069", rows, {(37, 0, len(rows[37][0]))})[2] == ["damage:37"]


def test_same_source_different_spans_and_missing_trials():
    rows = [("one two", True, "")]
    trial = dict(initial={"0": [[0, 3]]}, audit={"0": [[4, 7]]}, agreed={})
    allowed = {(0, 0, 3), (0, 4, 7)}
    result = replay("0067", rows, [trial]*5, allowed)
    assert result["agreed"] == [(1, 0, [])]*5
    with pytest.raises(ValueError, match="incomplete"):
        replay("0067", rows, [trial]*4, allowed)
    with pytest.raises(ValueError, match="unknown span"):
        replay("0067", rows, [trial]*5, set())
    with pytest.raises(ValueError, match="intersection"):
        replay("0067", rows, [dict(trial, agreed=trial["initial"])]*5, allowed)
