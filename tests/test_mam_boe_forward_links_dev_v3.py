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
