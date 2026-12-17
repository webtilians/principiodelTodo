from observatory.mam_agenda_scope_probe_dev import ROWS, evaluate, match_label


def test_same_passage_budget_and_explicit_scope():
    out = evaluate()
    assert tuple(out["hybrid"][0].values()) == (6, 6, 6, 2)
    assert tuple(out["label"][0].values()) == (12, 12, 0, 0)
    assert sum(r[1] is None for r in out["label"][1]) == 3


def test_labels_are_not_a_natural_language_resolution_guarantee():
    assert match_label("¿Cuándo fue el primer paseo de Bellavista?", ROWS) is None
    assert match_label("¿Primera jornada Bellavista-La Palmera?",
                       (ROWS[0], ("other", *ROWS[0][1:]))) is None
    assert match_label("¿Primera jornada Bellavista-La Palmera? ¿Y segunda jornada Triana-Los Remedios?",
                       ROWS) is None
