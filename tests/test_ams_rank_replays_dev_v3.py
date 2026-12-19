from datetime import datetime

from observatory.ams_rank_replays_dev import evaluate, shadow_groups
from observatory.ams_shadow_source_replay import Grant
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus


def test_shadow_does_not_conflate_independent_or_ineligible_sources():
    source = ("same", "event", "r1")

    def record(rid, text="igual", status=MemoryStatus.ACTIVE):
        return MemoryRecord(id=rid, content=text, kind=MemoryKind.EPISODIC,
                            created_at=datetime(2026, 12, 16), importance=0.5, status=status)

    pool = [
        (record("old", status=MemoryStatus.FORGOTTEN), Grant("p", verified_origin=source)),
        (record("denied"), Grant("p", authorized=False, verified_origin=source)),
        (record("elsewhere"), Grant("q", verified_origin=source)),
        (record("current"), Grant("p", verified_origin=source)),
        (record("replay"), Grant("p", verified_origin=source)),
        (record("separate"), Grant("p", verified_origin=("independent", "event", "r1"))),
        (record("revision"), Grant("p", verified_origin=("same", "event", "r2"))),
        (record("changed", "otra cosa"), Grant("p", verified_origin=source)),
        (record("unknown"), Grant("p")),
    ]
    projected = shadow_groups(pool, "p")
    assert projected == {"current": ["current", "replay"], "separate": ["separate"],
                         "revision": ["revision"], "changed": ["changed"], "unknown": ["unknown"]}
    text_only = shadow_groups(pool, "p", unsafe_text_only=True)
    assert "separate" not in text_only and "separate" in text_only["current"]


def test_prior_misses_move_from_search_to_packing_without_more_hits():
    rows = evaluate()
    table = {(r["scope"], r["query"], r["k"], r["budget"], r["arm"]): r for r in rows}
    assert len(table) == 126
    for (scope, query, k, budget, arm), value in table.items():
        assert value["calls"] == 1 and len(value["initial"]) <= k
        if arm == "shadow":
            plain = table[scope, query, k, budget, "full"]
            deeper = table[scope, query, k, budget, "extra_one_diagnostic"]
            assert value["search_limit"] == plain["search_limit"] == k
            assert value["initial"] == deeper["initial"]
            assert set(value["found"]) >= set(plain["found"])
    sport = ("sport", "sport-date", 3, 390)
    assert table[sport + ("full",)]["absent"] == ["old"]
    assert table[sport + ("shadow",)]["found"] == ["current", "old"]
    assert table[sport + ("extra_one_diagnostic",)]["search_limit"] == 4
    for key in (("openstay", "history", 3, 390), ("boe", "boe-date", 3, 390)):
        full, shadow = table[key + ("full",)], table[key + ("shadow",)]
        assert full["absent"] and not shadow["absent"]
        assert shadow["packing_loss"] == full["absent"]
        assert shadow["found"] == full["found"]
