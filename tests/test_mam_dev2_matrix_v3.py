from observatory.mam_dev2_matrix import ARMS, evaluate


def test_generated_matrix_does_not_expose_dated_or_ungranted_evidence():
    outcome = evaluate()
    assert outcome["cases"] == 72
    for counts in outcome["strata"].values():
        assert counts["budget_violation"] == 0
        assert len({counts[f"{name}_calls"] for name in ARMS}) == 1
        for arm in ARMS:
            assert counts[f"{arm}_unsafe"] == counts[f"{arm}_certified"] == 0


def test_full_pair_audit_catches_rivals_in_both_generated_seeds():
    for seed in (20261215, 20261216):
        before = evaluate(seed)["strata"]
        after = evaluate(seed, check_full=True)["strata"]
        assert before["competition"]["linked_id"] < 12
        assert after["competition"]["linked_id"] == 12
        for stratum, row in after.items():
            assert row["linked_id"] >= before[stratum]["linked_id"]
            assert row["linked_id_unsafe"] == row["linked_id_certified"] == row["budget_violation"] == 0
