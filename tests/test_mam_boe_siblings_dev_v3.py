from observatory.mam_boe_siblings_dev import evaluate


def test_newer_correction_does_not_replace_other_fields():
    result = evaluate()
    assert result["stats"]["typed"] == dict(n=38, exact=38, false_when_absent=0, wrong_field_or_scope=0)
    assert result["stats"]["latest"]["wrong_field_or_scope"] > 0
    assert result["stats"]["hybrid"]["wrong_field_or_scope"] > 0
