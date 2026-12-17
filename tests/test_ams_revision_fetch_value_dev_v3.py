from observatory.ams_revision_fetch_value_dev import evaluate


def test_same_total_can_hide_lost_independent_evidence():
    result = evaluate()
    mixed = result["python", 355, "mixed"]
    paired = result["python", 355, "paired"]
    assert (mixed["gained"], mixed["lost"], mixed["worsened"]) == (8, 16, 8)
    assert paired["gained"] == 8 and paired["lost"] == 0
    assert sum(r["gained"] - r["lost"] for (d, cap, _), r in result.items()
               if (d, cap) == ("python", 355)) == 0


def test_roomier_packets_and_resident_only_corpus_separate_cost_from_gain():
    result = evaluate()
    py = [r for (d, cap, _), r in result.items() if (d, cap) == ("python", 525)]
    assert sum(r["reads"] for r in py) == 24
    assert sum(r["gained"] for r in py) == 16
    assert sum(r["lost"] for r in py) == 0
    assert all(r["reads"] == r["changed"] == 0
               for (d, _, _), r in result.items() if d == "ubuntu")
