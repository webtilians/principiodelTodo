from observatory.mam_maspalomas_query_scope_dev import evaluate, guarded


def test_query_scope_quarantines_quoted_round():
    assert guarded('La etiqueta «vacantes» no me orienta. ¿Qué ocurre?') == "clarify"


def test_query_scope_does_not_compare_for_two_mentions_alone():
    assert guarded("Veo la primera convocatoria y las vacantes. ¿Qué hago?") == "clarify"


def test_query_scope_oracle_and_each_arm_has_same_cases():
    out = evaluate()
    total = 2 * len(out["trace"])
    assert out["arms"]["oracle"]["total"]["exact"] == total
    assert all(arm["total"]["n"] == total for arm in out["arms"].values())
