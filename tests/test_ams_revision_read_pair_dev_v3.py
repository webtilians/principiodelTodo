from observatory.ams_revision_read_pair_dev import PACK, choose, evaluate_reads, packet


def test_pair_does_not_consume_space_when_it_cannot_fit_or_has_no_cue():
    a, b = PACK[:2]
    ranked = [a, PACK[6]]
    by_group = {a.group: (a, b)}
    cap = len(packet(a))
    assert choose("¿qué cambió?", ranked, by_group, cap, "pair")[:2] == choose(
        "¿qué cambió?", ranked, by_group, cap, "hybrid")[:2]
    assert choose("¿qué usa glob?", ranked, by_group, 999, "pair") == choose(
        "¿qué usa glob?", ranked, by_group, 999, "hybrid")


def test_probe_measures_equal_budgets_and_separates_mixed_queries():
    out = evaluate_reads()
    assert len(out) == 24
    for (cap, _, kind), row in out.items():
        assert row["bytes"] <= row["queries"] * cap
        assert row["total"] == (72 if kind.startswith("mixed") else 48)
        assert row["lookups"] <= row["queries"]

def test_guard_keeps_unique_matching_terms_but_does_not_guarantee_semantic_coverage():
    a, b = PACK[:2]
    walk = PACK[6]
    groups = {a.group: (a, b)}
    cap = max(len(packet(a)) + len(packet(b)), len(packet(a)) + len(packet(walk)))
    assert choose("qué cambió en glob y enlaces", [a, walk], groups, cap,
                  "lexical-guard")[0] == (a.rid, walk.rid)
    assert choose("qué cambió en glob y vínculos", [a, walk], groups, cap,
                  "lexical-guard")[0] == (a.rid, b.rid)
