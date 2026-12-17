from observatory.ams_e5_split_gate_dev import parse


def test_explicit_boundaries_and_scope_preservation():
    assert parse("¿A?; ¿B?", "guard") == ("¿A?", "¿B?")
    assert parse("Antes; ¿A?", "guard") == ("Antes; ¿A?",)
    assert parse("¿A y B?", "guard") == ("¿A y B?",)
