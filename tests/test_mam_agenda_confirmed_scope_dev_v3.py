from observatory.mam_agenda_confirmed_scope_dev import ROWS_LOCAL, SCOPE, gated, summary


def test_confirmed_scope_correction_keeps_valid_original_shorthand():
    result = summary()
    assert result["original_confirmed"] == dict(correct=5, abstained=9, wrong=0, missed=0)
    assert result["original_unconfirmed"] == dict(correct=0, abstained=9, wrong=0, missed=5)


def test_wrong_city_and_edition_do_not_inherit_active_scope():
    result = summary()
    assert result["extended_confirmed"] == dict(correct=3, abstained=7, wrong=0, missed=0)
    assert result["extended_unconfirmed"] == dict(correct=1, abstained=7, wrong=0, missed=2)
    assert gated("Málaga 2018: paseo 11", ROWS_LOCAL, confirmed=SCOPE) is None
    assert gated("Sevilla 2018: paseo 11", ROWS_LOCAL)[0] == "bellavista-2"


def test_repeated_ordinal_and_foreign_claim_do_not_resolve():
    assert gated("paseo 11 de Bellavista en Bélmez", ROWS_LOCAL, confirmed=SCOPE) is None
    assert gated("paseo 11 de Bellavista", (*ROWS_LOCAL, ROWS_LOCAL[3]), confirmed=SCOPE) is None
