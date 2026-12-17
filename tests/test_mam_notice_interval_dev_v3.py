from observatory.mam_notice_concurrent_dev import evaluate as prior
from observatory.mam_notice_interval_dev import A, B, evaluate, decide


def test_overlapping_windows_need_not_start_at_the_same_time():
    assert evaluate() == {"same_start": 22, "active_overlap": 28,
                          "same_start_conflicts": 0, "active_overlap_conflicts": 6}
    assert prior()["guarded"] == 22


def test_same_clock_boundary_ends_the_correction_not_the_original_window():
    edge = (("b", "a"),)
    assert decide((A, B), 2, 12, edge, same_start=False) == ("paper", {"b"})
    assert decide((A, B), 2, 13, edge, same_start=False) == ("digital", {"a"})
