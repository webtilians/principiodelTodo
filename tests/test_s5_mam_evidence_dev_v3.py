from observatory.s5_mam_evidence_dev import evaluate, field_for


def test_citation_boundary_reports_evidence_and_uncertainty_separately():
    assert field_for("No me refiero a la ubicación. ¿Qué plazo de solicitud?") == "deadline"
    assert field_for("¿Ubicación y canal?") is None
    outcome = evaluate()
    assert outcome["scores"]["linked_checked"]["wrong_scope"] == 0
    assert outcome["strata"]["conflict"]["linked_checked"]["exact"] == 4
    assert outcome["strata"]["implicit"]["linked_checked"]["exact"] == 0
