from observatory.mam_boe_phase_dev import evaluate


def test_boe_phase_keeps_deadline_role_dossier_and_visibility():
    a = evaluate()["arms"]
    final = a["phase-typed"]
    assert final["exact"] == final["n"] == 42
    assert final["wrong_scope"] == final["wrong_phase"] == final["unavailable"] == 0
