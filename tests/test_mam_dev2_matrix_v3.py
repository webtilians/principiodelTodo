from observatory.mam_dev2_matrix import ARMS, evaluate


def test_generated_matrix_does_not_expose_dated_or_ungranted_evidence():
    outcome = evaluate()
    assert outcome["cases"] == 72
    for counts in outcome["strata"].values():
        assert counts["budget_violation"] == 0
        assert len({counts[f"{name}_calls"] for name in ARMS}) == 1
        for arm in ARMS:
            assert counts[f"{arm}_unsafe"] == counts[f"{arm}_certified"] == 0
