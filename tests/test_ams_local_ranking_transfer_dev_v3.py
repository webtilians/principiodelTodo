from collections import Counter

from observatory.ams_local_ranking_transfer_dev import results


def test_transfer_keeps_regressions_and_gains_separate():
    totals = {}
    for (domain, form, cap, alg, size, _), v in results().items():
        totals.setdefault((domain, form, cap, alg, size), Counter()).update(v)
    for domain, pair in (("python", (80, 72)), ("ubuntu", (64, 48))):
        assert tuple(totals[domain, "paraphrase", 355, a, 128]["evidence"]
                     for a in ("word", "char")) == pair
    assert totals["python", "paraphrase", 525, "word", 128]["complete"] == 32
    assert totals["python", "paraphrase", 525, "char", 128]["complete"] == 24
    assert totals["ubuntu", "paraphrase", 525, "char", 1024]["evidence"] == 80
    assert totals["ubuntu", "paraphrase", 355, "char", 1024]["evidence"] == 48
