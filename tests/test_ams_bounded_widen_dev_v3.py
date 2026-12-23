from observatory.ams_bounded_widen_dev import ARMS, CAP, K, evaluate


def test_single_extra_stops_working_as_verified_replays_accumulate():
    rows = list(evaluate())
    assert len(rows) == 105
    expected = {"fixed-3": (0, 0, 15), "fixed-4": (3, 1, 15), "fixed-6": (6, 2, 15),
                "retry-6": (6, 2, 30), "shadow-3": (15, 5, 15)}
    for arm in ARMS:
        sample = [r for r in rows if r["arm"] == arm and r["origin_mode"] == "verified"]
        assert (sum(r["found"] for r in sample), sum(r["delivered"] for r in sample),
                sum(len(r["limits"]) for r in sample)) == expected[arm]
        assert all(len(r["ranked"]) <= K and max(r["limits"]) <= CAP for r in sample)
    table = {(r["scope"], r["repeats"], r["arm"]): r for r in rows if r["origin_mode"] == "verified"}
    for (scope, repeats, arm), value in table.items():
        if arm == "retry-6":
            fixed = table[scope, repeats, "fixed-6"]
            assert value["ranked"] == fixed["ranked"]
            assert value["raw_returned"][-1] == fixed["raw_returned"][0]


def test_identical_text_with_independent_or_unknown_provenance_never_retries():
    rows = [r for r in evaluate() if r["origin_mode"] in {"unverified", "independent"}]
    for r in rows:
        if r["arm"] == "retry-6":
            assert not r["trigger"] and r["limits"] == [K]
    by_case = {(r["scope"], r["origin_mode"], r["arm"]): r for r in rows}
    for (scope, mode, arm), row in by_case.items():
        if arm == "shadow-3":
            assert row["ranked"] == by_case[scope, mode, "fixed-3"]["ranked"]
