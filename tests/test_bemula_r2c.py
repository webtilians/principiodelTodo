import json
from types import SimpleNamespace as NS
import pytest
from scripts.bemula100_r2c import replay


def client(matches):
    def create(**kwargs):
        data = json.dumps({"matches": matches})
        return NS(choices=[NS(message=NS(content=data))])
    return NS(model="stub", _client=NS(chat=NS(completions=NS(create=create))))


def test_partial_edit_and_duplicates():
    text = "I rent a boat and enjoy swimming."
    edits, after = replay(client([{"id": 1, "quote": "I rent a boat"}]),
                          "forget the rental", [text, text, "I teach art."], "C")
    assert set(edits) == {"0", "1"}
    assert all("boat" not in after[i] and "swimming" in after[i] for i in edits)
    assert after["2"] == "I teach art."


@pytest.mark.parametrize("quote", ["", "invented", "blue"])
def test_invalid_or_ambiguous_quote(quote):
    with pytest.raises(ValueError):
        replay(client([{"id":1, "quote":quote}]), "forget colours",
               ["blue blue green"], "C")


def test_no_matching_assertion():
    assert replay(client([]), "forget the trip", ["I sing."], "C") == ({}, {"0":"I sing."})


def test_overlapping_edits():
    with pytest.raises(ValueError):
        replay(client([{"id":1,"quote":"red car"}, {"id":1,"quote":"car"}]),
               "forget transport", ["red car"], "C")


def test_indexed_coverage_and_provenance():
    from scripts.bemula100_r2c_indexed import build, edit, measure
    text = "At dawn, I swim and I run."
    data = build([text, text])
    assert data[2][0] == [[1, "At dawn, I swim"], [2, "I run."]]
    rows = [(text, "At dawn, I swim", "I run")] * 2
    assert measure(rows, edit(data, {1}), True) == (0, 0)
    assert measure(rows, {"0": [(9, 15)], "1": [(0, len(text))]}, True) == (1, 1)
    with pytest.raises(ValueError):
        edit(data, {3})
    data[0]["0"].content = "Different source."
    with pytest.raises(ValueError):
        edit(data, {1})
