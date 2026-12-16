from scripts.bemula100_evidence import MemoryRecord, MemoryKind, index, plan, predicate
import pytest


def test_repeated_facts_and_unrelated_proposals():
    source = ["I run on Sunday mornings, and I paint portraits.",
              "I run on Sunday mornings. I like chess.", "I paint portraits."]
    records = {str(n): MemoryRecord(s, MemoryKind.EPISODIC, 0.6, id=str(n))
               for n, s in enumerate(source)}
    groups = index("a", records)
    removed, after, residual, deferred = plan("a", records, "forget my routines",
                                              groups, set(range(len(groups))))
    assert set(removed) == {"0", "1"}
    assert "paint portraits" in after["0"] and "chess" in after["1"]
    assert after["2"] == source[2] and residual == 0 and deferred
    assert records["0"].content == source[0]
    with pytest.raises(ValueError):
        plan("b", records, "forget my routines", groups, {0})


def test_unsupported():
    with pytest.raises(ValueError):
        predicate("forget that")

def test_continuing_education():
    from scripts.bemula100_evidence import anchor
    rule = predicate("delete my education")
    assert anchor(rule, "I take evening courses in music.")
    assert anchor(rule, "I read medical journals.")
    assert not anchor(rule, "Could I take a course?")
    assert not anchor(rule, "I read the news.")
