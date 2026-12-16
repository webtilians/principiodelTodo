from datetime import datetime
from types import SimpleNamespace

from observatory.ams_equal_budget_dev import _pack, evaluate
from observatory.ams_shadow_source_replay import Grant


def test_equal_text_body_can_share_packet_space_without_losing_either_id():
    c = [(SimpleNamespace(id=rid, content="cláusula " * 7, created_at=datetime(2026, 8, 3)),
          Grant("es", verified_origin=(rid, "event", "r1"))) for rid in ("A", "B")]
    ids, bytes_used = _pack(c, "hybrid_group_ids", 200)
    assert ids == ["A", "B"]
    assert _pack(c, "hybrid", bytes_used)[0] == ["A"]
    assert _pack(c, "hybrid_group_ids", bytes_used - 1)[0] == ["A"]


def test_frozen_corpus_compares_ranking_and_gates_without_changing_persistence():
    rows = {(r["case"], r["budget"], r["arm"]): r for r in evaluate()}
    main = [rows["all", 390, arm] for arm in
            ("chronological", "hybrid", "hybrid_verified", "hybrid_text", "hybrid_group_ids")]
    assert all(r["required"] == 96 and r["queries"] == 48 for r in main)
    assert main[-1]["complete"] > main[1]["complete"]
    assert rows["independent", 390, "hybrid_group_ids"]["complete"] == 8
    assert rows["independent", 390, "hybrid_text"]["complete"] == 0
    assert rows["crowded", 390, "hybrid_group_ids"]["complete"] == 0
