from datetime import datetime
from types import SimpleNamespace

from observatory.ams_evidence_first_dev import ARMS, defer_verified_replays, evaluate
from observatory.ams_shadow_source_replay import Grant


def test_only_verified_replay_moves_behind_independent_records():
    body = "Mismo texto, distinta prueba."
    origin = ("editor-1", "r", "v1")
    cases = (
        ("a", "project", origin),
        ("replay", "project", origin),
        ("separate", "project", ("editor-2", "r", "v1")),
        ("revision", "project", ("editor-1", "r", "v2")),
        ("other-project", "other", origin),
        ("unverified", "project", None),
    )
    pool = [(SimpleNamespace(id=rid, content=body, created_at=datetime(2026, 12, 16)),
             Grant(scope, verified_origin=source)) for rid, scope, source in cases]
    assert [r.id for r, _ in defer_verified_replays(pool)] == [
        "a", "separate", "revision", "other-project", "unverified", "replay"]


def test_replay_deferral_matches_verified_control_not_a_net_evidence_gain():
    rows = {(r["domain"], r["query"], r["k"], r["budget"], r["arm"]): r for r in evaluate()}
    assert len(rows) == 42 * len(ARMS)
    for (domain, name, k, budget, arm), value in rows.items():
        assert value["bytes"] <= budget and set(value["ids"]) <= set(value["ranking"])
        if arm == "new_sources_first":
            plain = rows[domain, name, k, budget, "hybrid_verified"]
            assert value["kept"] == plain["kept"] and value["absent"] == plain["absent"]
    key = ("sport", "sport-date", 5, 390)
    assert rows[key + ("hybrid",)]["kept"] == rows[key + ("hybrid_group_ids",)]["kept"] == ["current"]
    assert rows[key + ("hybrid_verified",)]["kept"] == rows[key + ("new_sources_first",)]["kept"] == ["current", "old"]
    assert rows[key + ("new_sources_first",)]["bytes"] == 379
    assert rows["sport", "sport-date", 3, 390, "new_sources_first"]["absent"] == ["old"]
