from observatory.ams_e5_chapter_pair_dev import pair
from observatory.ams_e5_rust_transfer_dev import ROWS
from observatory.ams_revision_read_pair_dev import packet


def test_companion_does_not_evict_for_append_and_single_cue_guard():
    a,b,c = ROWS[:3]
    base = ((a.rid,c.rid),len(packet(a))+len(packet(c)))
    cost = len(packet(a))+len(packet(b))
    ranked=(a,b,c)
    assert pair("qué cambia",ranked,base,cost,"gated")==base
    assert pair("qué cambia y cuándo",ranked,base,cost,"append")==base
    assert pair("qué cambia y cuándo",ranked,base,cost,"gated")==((a.rid,b.rid),cost)
