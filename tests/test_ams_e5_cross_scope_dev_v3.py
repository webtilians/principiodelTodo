from observatory.ams_e5_cross_scope_dev import CASES, interleave, slots


def test_split_books_at_most_five_slots_without_refilling_duplicates():
    assert all(sum(slots(len(parts))) == 5 for parts in CASES)
    assert interleave((("x", "y", "z"), ("x", "a"))) == ("x", "y", "a", "z")
    for parts in CASES:
        assert len({scope for scope, _, _ in parts}) == len(parts)
        assert all(gold for _, _, gold in parts)
