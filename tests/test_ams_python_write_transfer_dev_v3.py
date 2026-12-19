from observatory.ams_python_write_transfer_dev import evaluate_transfer


def test_transfer_keeps_common_denominator_and_reports_missing_evidence():
    out = evaluate_transfer()
    assert len(out) == 20
    for (_, _, arm), row in out.items():
        assert row["total"] == 104
        assert row["total"] == row["recovered"] + row["ranking_loss"] + row["storage_loss"]
        if arm == "save-all":
            assert row["storage_loss"] == 0
