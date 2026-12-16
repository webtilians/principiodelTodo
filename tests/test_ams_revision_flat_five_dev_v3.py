from observatory.ams_revision_flat_five_dev import evaluate_flat


def test_stronger_control_uses_same_packet_budget_and_only_one_ranking_call():
    out = evaluate_flat()
    assert len(out) == 60
    for (_, cap, arm, _), row in out.items():
        assert row["bytes"] <= cap * row["queries"]
        assert row["inspected"] <= 5 * row["queries"]
        if arm in {"hybrid5", "cover5"}:
            assert row["calls"] == row["queries"]
        assert row["good"] <= row["evidence"]
