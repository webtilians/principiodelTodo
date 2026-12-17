from observatory.mam_agenda_query_scope_dev import SANTA, SEV, evaluate_text, extract


def test_rejecting_unparsed_residue_makes_unknown_scope_visible():
    results = evaluate_text()
    assert results[True] == dict(good=6, abstain=10, wrong=0, missed=2)
    assert results[False]["wrong"] >= 4


def test_cannot_inherit_scope_across_other_locality_or_edition():
    assert extract("Para Cádiz, ¿qué fecha de la ruta 2?", SANTA) == ()
    assert extract("Senderos provinciales de Sevilla 2027: ruta 2", SEV) == ()
    assert extract("Santa María en Ruta 2026: ruta 2", SEV) == ("boeza",)
