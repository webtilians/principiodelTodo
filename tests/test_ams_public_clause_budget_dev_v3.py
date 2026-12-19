from observatory.ams_public_clause_budget_dev import DOCS, evaluate, summary


def test_equal_limits_and_stable_sources():
    rows = list(evaluate())
    assert len(rows) == 7 * 2 * 3 * 4
    for r in rows:
        assert r["used"] <= r["budget"] and len(r["ranked"]) <= r["limit"]
        assert all(rid in r["ranked"] and DOCS[rid][0].startswith("https://")
                   and n < len(DOCS[rid][1]) for rid, n in r["ids"])
    for limit in (3, 4):
        for budget, orphans in ((125, 1), (225, 2), (390, 0)):
            subset = [r for r in rows if r["budget"] == budget and r["limit"] == limit]
            assert all(len({tuple(r["ranked"]) for r in subset if r["query"] == q}) == 1
                       for q in {r["query"] for r in subset})
            assert sum(r["orphaned"] for r in subset if r["arm"] == "clauses") == orphans
            assert not any(r["orphaned"] for r in subset if r["arm"] == "guarded")


def test_evidence_comparison():
    sums = summary()
    for limit in (3, 4):
        assert [sums[limit, b, "guarded"]["kept"] for b in (125, 225, 390)] == [6, 12, 16]
        assert [sums[limit, b, "whole"]["kept"] for b in (125, 225, 390)] == [0, 2, 15]
        assert [sums[limit, b, "guarded"]["complete"] for b in (125, 225, 390)] == [0, 3, 7]
        assert not any(sums[limit, b, "guarded"]["absent"] for b in (125, 225, 390))
