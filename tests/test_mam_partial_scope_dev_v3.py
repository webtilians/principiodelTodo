from observatory.mam_partial_scope_dev import CAP, QUERIES, evaluate


def test_partial_queries_get_concrete_options_without_invented_scope():
    rows = evaluate()
    assert len(rows) == len(QUERIES) * 3 * 3
    for arm, expected in (("hybrid-expanded", 5), ("facet-relations", 9),
                          ("metadata-filtered-diverse", 9)):
        subset = [r for r in rows if r["arm"] == arm]
        clarified = [r for r in subset if r["status"] == "clarify-with-options"]
        assert len(clarified) == expected
        for r in clarified:
            assert {sig[2] for sig in r["alternatives"]} == {2026, 2027}
            assert not r["answers"]
        for r in subset:
            assert len(r["evidence"]) <= 2 and r["bytes"] <= CAP and r["calls"] <= 2
            if r["query"] == "national-27":
                assert r["answers"] == {"master40": "unverified"}
            elif r["query"] == "cup-26":
                assert r["answers"] == {"master40": "verified-present"}
            elif r["query"] in {"no-year", "wrong-series", "no-location"}:
                assert not r["evidence"] and not r["answers"]
                expected_status = {"no-year": "needs-year", "wrong-series": "no-scoped-evidence",
                                   "no-location": "needs-location"}[r["query"]]
                assert r["status"] == expected_status


def test_partial_facet_edges_match_equal_output_metadata_filter():
    rows = {(r["query"], r["k"], r["arm"]): r for r in evaluate()}
    for (query, k, arm), value in rows.items():
        if arm == "facet-relations":
            flat = rows[query, k, "metadata-filtered-diverse"]
            assert value["second"] == flat["second"] and value["evidence"] == flat["evidence"]
    assert rows["short-date", 2, "hybrid-expanded"]["status"] == "needs-year"
    assert rows["short-date", 2, "facet-relations"]["status"] == "clarify-with-options"
