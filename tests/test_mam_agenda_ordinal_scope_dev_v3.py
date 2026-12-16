from observatory.mam_agenda_ordinal_scope_dev import ROWS, WALKS, evaluate, select


def test_new_wording_and_abstention():
    out = evaluate()
    assert tuple(out["complete-label"][0].values()) == (0, 9, 0)
    assert tuple(out["ordinal"][0].values()) == (5, 7, 2)


def test_same_number_cannot_resolve_duplicated_row():
    rows = tuple(r for r in ROWS if r[1] == WALKS)
    duplicate = ("other", *rows[0][1:])
    assert select("primer paseo", (*rows, duplicate), edition=2018) is None
    assert select("primer paseo", rows, edition=2019) is None
    assert select("primer paseo", ROWS, edition=2018) is None
