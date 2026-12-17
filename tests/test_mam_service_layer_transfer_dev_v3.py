from observatory.mam_service_layer_transfer_dev import CASES, evaluate, resolve


def test_route_layer_effective_and_publication_are_independent():
    for _, route, layer, cutoff, target, expected in CASES:
        ids = resolve(route, layer, cutoff, target, scoped=True)
        assert ids == expected and len(ids) <= 2
    assert evaluate() == {"typed": 15, "date-layer-only": 12, "hybrid-evidence": 9}


def test_published_reopening_does_not_remove_active_road_leg_before_effective_time():
    before = ("avant-sevilla", "modalidad", "04-29", "04-30 11:59")
    at = ("avant-sevilla", "modalidad", "04-29", "04-30 12:00")
    assert resolve(*before, scoped=True) == ("march-transfer",)
    assert resolve(*at, scoped=True) == ("apr29-avant",)
    assert resolve(*before, scoped=False) == ("apr29-avant",)
