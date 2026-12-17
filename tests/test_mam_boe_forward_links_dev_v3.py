from observatory.mam_boe_forward_links_dev import ORACLE, PAGES, RULE, deadline_delta, evaluate, forward_target


def test_publisher_edges_are_typed_and_field_change_is_separate():
    assert {p.key: forward_target(p.publisher_reference) for p in PAGES[3:]} == ORACLE
    line = PAGES[4].publisher_reference
    assert forward_target(line + "\nVéase también BOE-A-2025-26629.") == "BOE-A-2025-27065"
    assert forward_target(line + "\n" + PAGES[3].publisher_reference) is None
    assert forward_target("Menciona BOE-A-2025-27065.") is None
    assert deadline_delta(PAGES[-1].section) is None
    assert deadline_delta(PAGES[4].section) == "2026-02-12"


def test_january_deadline_survives_february_update_to_other_field():
    rows = {(r["original"], r["date"], r["k"], r["arm"]): r for r in evaluate()["outcomes"]}
    for arm in ("hybrid", "expanded-hybrid", "extracted", "manual"):
        before = rows["BOE-A-2025-27065", "2026-01-26", 2, arm]
        assert before["value"] == RULE
        assert [x["id"] for x in before["evidence"]] == ["BOE-A-2025-27065"]
        for day in ("2026-01-27", "2026-02-09"):
            after = rows["BOE-A-2025-27065", day, 2, arm]
            assert after["value"] == "2026-02-12"
            assert {x["id"] for x in after["evidence"]} == {"BOE-A-2025-27065", "BOE-A-2026-1953"}
    assert rows["BOE-A-2025-27156", "2026-01-27", 2, "extracted"]["status"] == "insufficient"


def test_prefiltering_future_publications_frees_a_real_candidate_slot():
    raw = {(r["original"], r["date"], r["k"], r["arm"]): r for r in evaluate()["outcomes"]}
    visible = {(r["original"], r["date"], r["k"], r["arm"]): r
               for r in evaluate(prefilter_publication=True)["outcomes"]}
    key = ("BOE-A-2025-27156", "2026-01-26", 2, "extracted")
    assert raw[key]["status"] == "insufficient"
    assert "BOE-A-2026-2102" in raw[key]["initials"]
    assert visible[key]["value"] == RULE
    assert [r["id"] for r in visible[key]["evidence"]] == ["BOE-A-2025-27156"]
    assert "BOE-A-2026-2102" not in visible[key]["initials"]
    assert visible["BOE-A-2025-27156", "2026-01-27", 2, "extracted"]["status"] == "insufficient"


def test_entity_first_ranking_recovers_the_missing_anchor_at_the_same_limit():
    rows = evaluate(prefilter_publication=True, rank_entity_only=True)["outcomes"]
    row = next(r for r in rows if (r["original"], r["date"], r["k"], r["arm"]) ==
               ("BOE-A-2025-27156", "2026-01-27", 2, "extracted"))
    assert "BOE-A-2025-27156" in row["initials"]
    assert row["value"] == RULE
    assert [r["id"] for r in row["evidence"]] == ["BOE-A-2025-27156"]

    deadlines = dict(zip((p.key for p in PAGES[:3]), ("2026-02-10", "2026-02-12", "2026-02-13")))

    def expected(r):
        later = r["date"] == "2026-02-09" or (
            r["date"] == "2026-01-27" and r["original"] != "BOE-A-2025-27156")
        return deadlines[r["original"]] if later else RULE

    original = evaluate(prefilter_publication=True)["outcomes"]
    for result, simple, directed in ((original, 24, 26), (rows, 26, 27)):
        for arm in ("hybrid", "expanded-hybrid", "extracted", "manual"):
            arm_rows = [r for r in result if r["arm"] == arm]
            assert len(arm_rows) == 27
            assert sum(r["value"] == expected(r) for r in arm_rows) == (
                simple if arm == "hybrid" else directed)
