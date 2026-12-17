from observatory.mam_turn_scope_dev import evaluate, resolved


def test_turn_scope_no_cross_thread_inheritance_and_no_writeback():
    args = ("Quiero las vacantes", "person", "same")
    assert resolved(*args, "other", 1, 20261216, "¿Y el cupo?", 20261217, "guarded") == "clarify"
    assert resolved(*args, "same", 1, 20261216, "¿Y el cupo?", 20261217, "guarded") == "vacantes"


def test_turn_scope_same_bank_and_order_stability():
    out = evaluate()
    n = 2 * len(out["trace"])
    assert all(v["total"]["n"] == n for v in out["arms"].values())
