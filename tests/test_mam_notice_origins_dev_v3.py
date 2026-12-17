from observatory.mam_notice_origins_dev import CASES, origins_report


def test_typed_origin_traversal_matches_certified_flat_without_false_witnesses():
    for _, rows, candidates, labels, status, witnesses in CASES:
        for order in (rows, rows[::-1]):
            for arm in ("root", "flat"):
                assert origins_report(order, candidates, labels, arm=arm) == (status, witnesses)


def test_same_value_does_not_make_two_independent_copies_or_settle_a_conflict():
    _, rows, candidates, labels, *_ = CASES[2]
    assert origins_report(rows, candidates, labels, arm="direct")[0] == "corroborated"
    assert origins_report(rows, candidates, labels, arm="root") == ("one_origin", {"p"})
    _, rows, candidates, labels, *_ = CASES[9]
    assert origins_report(rows, candidates, labels, arm="root") == ("conflict", {"b", "p"})
