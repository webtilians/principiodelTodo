from observatory.mam_recall_boundary_dev import run_probe


def test_recall_forwarding_harness_has_positive_controls():
    o = run_probe()
    assert o["positive_controls"] == {"query": True, "project": True, "kind": True}
    assert len(o["traces"]) == 7
    # Equality is an observation in the frozen result, not a forever invariant.
