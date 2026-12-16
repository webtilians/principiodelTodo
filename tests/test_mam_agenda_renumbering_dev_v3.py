from observatory.mam_agenda_renumbering_dev import ROWS, SEV, evaluate, scoped


def test_new_programmes_require_identity_after_an_ordinal_changes():
    out = evaluate()
    assert out["scoped-ordinal"] == dict(good=5, abstain=6, wrong=0, missed=1)
    assert out["scoped-flat"] == out["scoped-edge"] == dict(good=6, abstain=6, wrong=0, missed=0)


def test_multiple_candidates_are_unresolved_and_ordinal_reuse_does_not_bind():
    extra = ("mar-another", SEV, 4, "marinaleda casilla de josé", "2026-06-15", True)
    assert scoped(ROWS, SEV, 1, "marinaleda casilla de josé", False, lookup=lambda _: ROWS) == ()
    assert scoped(ROWS, SEV, 1, "marinaleda casilla de josé", True, lookup=lambda _: (*ROWS, extra)) == ()
