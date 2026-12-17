from observatory.ams_revision_flat_five_dev import FRONTS
from observatory.ams_revision_redundant_read_dev import choose_resident, evaluate


def test_resident_shortcut_preserves_exact_packet_order_and_bytes():
    results = evaluate()
    assert len(results) == 4
    assert all(row["differences"] == 0 and row["new_reads"] < row["old_reads"]
               for row in results.values())


def test_ranked_group_labels_do_not_prove_complete_pair():
    _, corpus, _ = FRONTS[0]
    pair = tuple(p for p in corpus if p.group == "glob")
    assert len(pair) == 2
    for index in ({}, {"glob": (pair[0].rid, "absent")}, {"glob": (pair[0].rid,) * 2}):
        seen = []
        def fetch(group):
            seen.append(group)
            return pair
        ids, _, reads, skipped = choose_resident("Qué cambió en glob", pair, fetch, index, 525)
        assert ids == tuple(p.rid for p in pair)
        assert seen == ["glob"] and reads == 1 and not skipped
