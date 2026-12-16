from observatory.ams_ubuntu_pair_transfer_dev import CASES, PACKETS, evaluate_transfer


def test_transfer_keeps_originals_and_counts_evidence_at_equal_byte_caps():
    assert len({p.rid for p in PACKETS}) == 9
    out = evaluate_transfer()
    assert len(out) == 18
    for (cap, _, stratum), row in out.items():
        assert row["bytes"] <= row["queries"] * cap
        assert row["total"] == 8 * sum(len(gold) for group, _, gold in CASES if group == stratum)
        assert row["lookups"] <= row["queries"]
