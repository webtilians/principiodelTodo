from observatory.ams_delayed_write_budget_dev import Packet
from observatory.ams_feedback_write_dev import fit, marker


def test_protection_counts_marker_and_cannot_exceed_cap():
    a, b = Packet("a","a","s","a"), Packet("b","b","s","b")
    rows = [a,b]
    assert fit(rows, len(a.wire)+len(b.wire), "a") == "a"
    assert rows == [a]
    assert len(a.wire)+marker("a") <= len(a.wire)+len(b.wire)


def test_too_large_protection_cannot_resurrect_a_record():
    a = Packet("a","a","s","a")
    rows = [a]
    assert fit(rows, len(a.wire), "a") is None
    assert rows == [a]
