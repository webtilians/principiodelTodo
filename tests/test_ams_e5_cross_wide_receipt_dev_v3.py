import json
from pathlib import Path


def test_a_wider_single_query_is_not_the_same_cost_or_evidence_as_splitting():
    root = Path(__file__).resolve().parents[1] / "observatory"
    before = json.loads((root / "ams_e5_cross_scope_result_dev.json").read_text())
    after = json.loads((root / "ams_e5_cross_wide_result_dev.json").read_text())
    assert all(after[arm] == row for arm, row in before.items())
    w = after["525-global-wide"]
    s = after["525-split-global"]
    assert w["complete"] == s["complete"] == 48
    assert (w["calls"], s["calls"], w["unique"], s["unique"]) == (128, 288, 1280, 640)
    assert w["evidence"] - s["evidence"] == w["gained_vs_split"] - w["lost_vs_split"] == -24
    assert after["355-global-wide"]["gained_vs_split"] == after["355-global-wide"]["lost_vs_split"] == 0
