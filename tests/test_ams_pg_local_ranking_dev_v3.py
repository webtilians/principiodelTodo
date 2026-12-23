from collections import Counter

from observatory.ams_pg_local_ranking_dev import CharacterHash, evaluate


def test_spanish_character_features_do_not_depend_on_accents():
    control = CharacterHash(128)
    assert control.embed("EXPRESIÓN") == control.embed("expresion")
    assert len(control.embed("expresión")) == 128


def test_equal_dimensions_comparison_keeps_both_ranking_and_delivery_visible():
    combined = {}
    for (form, cap, algorithm, dimension, _), row in evaluate().items():
        combined.setdefault((form, cap, algorithm, dimension), Counter()).update(row)
    assert combined["paraphrase", 525, "word", 128] == {
        "candidate": 83, "evidence": 64, "complete": 24}
    assert combined["paraphrase", 525, "char", 128] == {
        "candidate": 96, "evidence": 80, "complete": 32}
    assert combined["paraphrase", 355, "char", 128]["evidence"] == 72
    assert combined["paraphrase", 525, "char", 1024]["evidence"] == 88
