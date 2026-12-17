from observatory.mam_notice_concurrent_dev import CASES, decide, evaluate
from observatory.mam_service_layer_transfer_dev import evaluate as prior


def test_conflict_requires_both_witnesses_without_a_valid_correction():
    sums = evaluate()
    assert sums["guarded"] == 2 * len(CASES)
    assert sums["guarded-conflicts"] == 4 and sums["latest-conflicts"] == 0
    assert sums["latest"] < sums["guarded"]


def test_new_conflict_lab_does_not_change_original_results():
    assert prior() == {"typed": 15, "date-layer-only": 12, "hybrid-evidence": 9}
    for rows, cutoff, target, edges, value, witnesses in CASES:
        assert decide(rows, cutoff, target, edges, conflict_aware=True) == (value, witnesses)
