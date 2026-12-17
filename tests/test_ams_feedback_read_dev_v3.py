from observatory.ams_delayed_write_budget_dev import Packet
from observatory.ams_feedback_read_dev import pack


def test_read_hint_cannot_inject_or_trim_originals():
    a, b = Packet("a","a","s","a"), Packet("b","b","s","b")
    assert pack([a], len(a.wire), "b") == [a]
    assert pack([a,b], len(a.wire), "b") == [b]
    assert pack([a,b], len(a.wire), "a") == [a]
