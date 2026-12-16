from observatory.mam_public_revision_dev import EVIDENCE_BYTES, evaluate


def test_reaches_verified_revision_without_rewriting_unrelated_field():
    rows = {(r["field"], r["time"], r["k"], r["arm"]): r for r in evaluate()}
    base = rows["deadline", "current", 2, "hybrid"]
    extra = rows["deadline", "current", 2, "expanded-hybrid"]
    linked = rows["deadline", "current", 2, "linked"]
    assert base["head"] == linked["head"] == extra["head"]
    assert base["value"] == extra["value"] == "2026-12-11"
    assert linked["value"] == "2026-12-18"
    assert linked["status"] == "last_visible_unverified"
    assert [item["id"] for item in linked["evidence"]] == ["deadline-initial", "extension"]
    assert linked["bytes"] <= EVIDENCE_BYTES and len(extra["calls"]) == len(linked["calls"]) == 2
    assert rows["deadline", "current", 6, "hybrid"]["value"] == "2026-12-18"
    for arm in ("hybrid", "expanded-hybrid", "linked"):
        winners = rows["winners", "current", 2, arm]
        assert winners["status"] == "visible_conflict" and winners["value"] is None
        assert {item["id"] for item in winners["evidence"]} == {"winners-pdf", "winners-web"}
    for phase in ("before", "not-yet-known"):
        known = rows["deadline", phase, 2, "linked"]
        assert known["value"] == "2026-12-11"
        assert [item["id"] for item in known["evidence"]] == ["deadline-initial"]
