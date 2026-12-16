from observatory.ams_delayed_write_budget_dev import (
    BASE_BYTES, GOLD, ORIGINALS, Packet, admit, evaluate, stream,
)


def test_delayed_questions_are_not_arguments_to_admission_and_cost_is_actual_wire():
    for replay in (False, True):
        s = stream(13, replay)
        assert len(s) == len(ORIGINALS) + (8 if replay else 0)
        assert set(p.event for p in s) == set(GOLD)
        for arm in ("recent", "proven-replay", "lexical-novelty"):
            for pct in (60, 80):
                budget = BASE_BYTES * pct // 100
                assert sum(len(p.wire) for p in admit(s, arm, budget)) <= budget


def test_identical_words_with_independent_origin_are_not_proven_replays():
    p = Packet("0", "x", "https://a.example", "contenido intacto")
    q = Packet("1", "y", "https://b.example", p.body)
    r = Packet("2", "x", p.source, p.body)
    s = Packet("3", "x", p.source, "corrección explícita")
    assert admit((p, q, r, s), "proven-replay", 10000) == (p, q, s)
    assert admit((p, q), "lexical-novelty", 10000) == (p,)


def test_retention_and_ranking_losses_are_separate_and_conserve_evidence():
    out = evaluate()
    for arm, result in out.items():
        assert result["total"] == result["recovered"] + result["storage_loss"] + result["ranking_loss"]
        assert result["total"] == result["retained"] + result["storage_loss"]
        if arm[-1] == "save-all":
            assert result["storage_loss"] == 0
