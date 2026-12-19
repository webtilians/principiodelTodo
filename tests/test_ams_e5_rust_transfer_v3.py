from observatory.ams_e5_rust_transfer_dev import CASES, ROWS, greedy


def test_new_source_and_packet_caps():
    assert len({r.source for r in ROWS}) == 6
    assert len({r.rid for r in ROWS}) == len(ROWS) == 12
    assert all(ids <= {r.rid for r in ROWS} for _,_,ids in CASES)
    assert greedy(ROWS,0) == ([],0)
    for cap in (355,525):
        ids, size = greedy(ROWS[:5],cap)
        assert ids and 0 < size <= cap
