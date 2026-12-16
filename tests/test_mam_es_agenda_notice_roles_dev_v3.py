import pytest
from observatory.mam_es_agenda_notice_roles_dev import candidates, evaluate


def test_new_source_clauses():
    rows = evaluate()
    names = ("last", "prior", "cue_no_weekday", "cue")
    assert [tuple(rows["prior_examples", name][0].values()) for name in names] == [
        (0, 2), (1, 0), (2, 0), (2, 0),
    ]
    assert [tuple(rows["additional_examples", name][0].values()) for name in names] == [
        (2, 4), (2, 0), (6, 1), (7, 0),
    ]
    assert rows["additional_examples", "cue"][1][5] == (
        "biblioteca-yincana", "date-conflict", None, "viernes 23 de mayo",
    )


@pytest.mark.parametrize("text, hint", [
    ("Si hay presupuesto, la nueva fecha será el 4 de marzo de 2027.", None),
    ("La nueva fecha será el 29 de febrero de 2027.", None),
    ("La nueva fecha será el 6 de marzo. La nueva fecha será el 7 de marzo.", 2027),
    ("La nueva fecha será el 6 de marzo. Próximamente comunicaremos la nueva fecha.", 2027),
    ("La nueva fecha será el 6 de marzo.", None),
    ("Nueva fecha 17/03/18.", 2026),
    ("Ningún cambio: se devuelve hasta el 20 de mayo de 2027.", 2027),
])
def test_abstain(text, hint):
    assert candidates(text, hint) == ("unresolved", None, None)
