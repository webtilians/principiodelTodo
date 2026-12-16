import pytest
from observatory.mam_es_agenda_transition_dev import evaluate, explicit_forward


def test_fixed_source_probe():
    got = evaluate()
    assert got["last_mentioned"]["counts"] == dict(
        exact=3, wrong_current_date=6, missed_reschedule=1, pending_correct=0, abstained_control=2
    )
    assert got["explicit_forward"]["counts"] == dict(
        exact=8, wrong_current_date=0, missed_reschedule=1, pending_correct=4, abstained_control=3
    )
    assert [r["case"] for r in got["explicit_forward"]["rows"] if r["got"] != r["expected"]] == [
        "la-pelona-new-before-old-in-prose"
    ]


@pytest.mark.parametrize("text", [
    "Si se confirma, la jornada prevista para el 15 de mayo se aplaza al 20 de mayo.",
    "Se estudia si la jornada prevista para el 15 de mayo se aplaza al 20 de mayo.",
    "La jornada prevista para el 15 de mayo no se aplaza al 20 de mayo.",
    "La jornada prevista para el 31 de abril se aplaza al 20 de mayo.",
    "La jornada prevista para el 15 de mayo se aplaza al 15 de mayo.",
    "La jornada prevista para el 15 de mayo se aplaza al 20 de mayo y habrá concierto.",
])
def test_abstain(text):
    assert explicit_forward(text) == ("abstain", None, None)
