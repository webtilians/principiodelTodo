from collections import Counter

from observatory.ams_pg_paraphrase_ceiling_dev import evaluate


def test_loss_is_partitioned_without_crediting_unavailable_evidence():
    out = evaluate()
    for row in out.values():
        assert row["total"] == sum(row[key] for key in
                                   ("budget_gap", "rank_gap", "pack_gap", "evidence"))
    def total(form, cap, arm):
        combined = Counter()
        for (f, c, a, _), row in out.items():
            if (form, cap, arm) == (f, c, a):
                combined.update(row)
        return combined
    assert total("original", 525, "cover")["evidence"] == 144
    assert total("paraphrase", 525, "cover") == {
        "total": 168, "budget_gap": 0, "rank_gap": 85, "pack_gap": 19,
        "evidence": 64, "complete": 24, "count": 80,
    }
    assert total("paraphrase", 355, "cover")["budget_gap"] == 32
