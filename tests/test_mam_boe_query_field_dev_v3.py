from observatory.mam_boe_query_field_dev import evaluate, select


def test_query_field_guard_never_treats_no_matching_words_as_proof_of_no_source():
    assert select("¿Cuánto margen dieron?", True) is None
    result = evaluate()["stats"]
    assert result["ambiguous"]["guarded"]["correct"] == 8
    assert result["implicit"]["guarded"]["correct"] == 0
