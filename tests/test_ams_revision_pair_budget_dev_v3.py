from observatory.ams_revision_pair_budget_dev import PACK, evaluate_pairs, pair_guard


def test_keeps_both_linked_records_instead_of_one_if_only_pair_fits():
    a, b, _, _, _, _, unique = PACK[:7]
    budget = len(a.wire) + len(b.wire)
    assert pair_guard((a, b, unique), budget) == (a, b)


def test_same_evidence_accounting_for_paired_and_unpaired_questions():
    rows = evaluate_pairs()
    assert len(rows) == 16
    for (_, _, kind), row in rows.items():
        assert row["total"] == 48
        assert row["recovered"] + row["storage_loss"] + row["ranking_loss"] == row["total"]
