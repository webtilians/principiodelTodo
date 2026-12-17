import json
from types import SimpleNamespace as NS
import pytest

from scripts.bemula100_r2d import build, decide, trial


def test_blind_calls_and_disputes():
    seen = []

    def create(**kw):
        seen.append(kw["messages"])
        ids = [1, 2] if len(seen) == 1 else [2, 3]
        return NS(choices=[NS(message=NS(content=json.dumps({"ids": ids})))])

    data = build(["One. Two.", "Three.", "Two."])
    result = trial(NS(create=create), "forget", data)
    assert seen[0][1:] == seen[1][1:] and seen[0][0] != seen[1][0]
    assert result["agreed"] == {"0": [(5, 9)], "2": [(0, 4)]}
    assert result["veto"] == [1] and result["audit_only"] == [3]


def test_disjoint_and_invalid():
    data = build(["One.", "Two."])
    assert decide(data, {1}, {2})["agreed"] == {}
    with pytest.raises(ValueError):
        decide(data, set(), {4})
    data[0]["0"].content = "Changed"
    with pytest.raises(ValueError):
        decide(data, {1}, set())
