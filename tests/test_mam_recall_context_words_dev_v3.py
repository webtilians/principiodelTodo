from observatory.mam_recall_context_words_dev import evaluate


def test_gates_keep_scope_and_searches_have_matched_limits():
    a = evaluate()["arms"]
    n = a["raw"]["all"]["n"]
    assert n == 72
    assert all(v["all"]["n"] == n for v in a.values())
    assert a["pre"]["all"]["wrong_scope"] == a["post"]["all"]["wrong_scope"] == 0
    assert a["pre"]["all"]["correct_empty"] == 18
