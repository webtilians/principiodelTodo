from observatory.mam_maspalomas_scope_dev import CLAUSES, choose, evaluate


def test_new_vacancy_does_not_change_original_scope_or_supply_exact_dates():
    assert choose(CLAUSES,"original",20261217,"propulsion","scoped")==("obligatoria",{"o-drive"})
    assert choose(CLAUSES,"vacantes",20261217,"propulsion","scoped")==("no obligatoria",{"n-drive"})
    assert choose(CLAUSES,"vacantes",20261217,"fechas","scoped")==("desconocido",set())


def test_scoped_flat_matches_witnesses_without_cross_round_leak():
    report=evaluate()
    assert report["arms"]["scoped"]=={"exact":report["runs_per_arm"],"wrong_scope":0}
    assert all(r.url.startswith("https://www.maspalomas.com/") for r in CLAUSES)
