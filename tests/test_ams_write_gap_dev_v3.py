from observatory.ams_delayed_write_budget_dev import Packet
from observatory.ams_write_gap_dev import originals_once, pack


def test_reclaim_gap_with_noncontiguous_notes():
    a, b, c = Packet("a","a","s","a"), Packet("b","b","s","b"*30), Packet("c","c","s","c")
    cap = len(a.wire) + len(c.wire)
    assert pack((a,b,c), cap, "fifo") == (c,)
    assert pack((a,b,c), cap, "recent-fit") == (a,c)
    assert pack((a,b,c), cap, "count-opt") == (a,c)


def test_same_words_independent_occurrences_are_kept():
    a, b, c = Packet("a","x","s","a"), Packet("b","y","s","a"), Packet("c","x","s","a")
    assert tuple(originals_once((a,b,c))) == (a,b)
