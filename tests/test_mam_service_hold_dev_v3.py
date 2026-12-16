from observatory.mam_service_hold_dev import NOTICE, decide, evaluate


def test_service_status_applies_to_members_without_overwriting_schedule_history():
    assert evaluate()["combined"]["correct"] == 13
    assert evaluate()["schedule"]["correct"] == 7
    assert decide("Bibliobús Ávila Becedas 15 de diciembre de 2026", NOTICE, scope="segovia") == ("planned", ("r1",))


def test_a_restart_forecast_does_not_confirm_a_new_visit():
    assert decide("Bibliobús Ávila Becedas 2 de enero de 2027", NOTICE) == ("restart-unconfirmed", ("hold",))
    assert decide("Bibliobús Ávila Becedas 2 de enero de 2027") == ("unknown", ())
