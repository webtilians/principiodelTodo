"""Tests for the synthetic AMS-DEV harness, never a real user account."""
from dataclasses import replace

import pytest

from observatory import adaptive_memory_selection as ams


def test_seed_is_reproducible_and_all_tasks_are_future():
    a = ams.generate(2901)
    assert a == ams.generate(2901)
    assert a != ams.generate(2902)
    ams.validate(a)
    assert ams.evaluate(a, 2901) == ams.evaluate(a, 2901)


def test_utility_feedback_is_delayed_and_future_changes_cannot_change_early_decisions():
    a = ams.generate(2901)
    # Alter the demand for late evidence; early admissions must be identical.
    late = {c.id for c in a.candidates if c.episode >= 30}
    changed = replace(a, tasks=tuple(ams.Task(t.episode, tuple(i for i in t.required if i not in late))
                                     for t in a.tasks if any(i not in late for i in t.required)))
    before = ams.evaluate(a, 2901)["trace"]
    after = ams.evaluate(changed, 2901)["trace"]
    assert before[:34] == after[:34]
    assert all(not row["shadow_support"] for row in before[:ams.HORIZON + 1])


def test_gate_protects_explicit_saves_and_decisions_even_after_negative_feedback():
    gate = ams.AdaptiveGate()
    for kind in ams.CATEGORIES:
        candidate = ams.Candidate("a", 0, "a statement", kind)
        for _ in range(20):
            gate.observe(candidate, False)
        assert gate.keep(candidate) == (kind in ams.PROTECTED)
        assert gate.keep(replace(candidate, explicit_save=True))


def test_all_arms_keep_within_baseline_and_matched_control_has_same_count():
    for seed in ams.DEV_SEEDS:
        corpus = ams.generate(seed)
        reports = ams.evaluate(corpus, seed)["arms"]
        baseline = reports["permissive"]
        assert baseline["kept"] == len(corpus.candidates)  # all fixture statements are gate-eligible
        assert baseline["missing_required"] == 0
        for arm in reports.values():
            assert arm["kept"] <= baseline["kept"]
            assert arm["required_kept"] + arm["missing_required"] == arm["required"]
            assert arm["protected_missing"] == 0
            assert arm["complete_tasks"] <= arm["total_tasks"]
        assert reports["random_matched"]["kept"] == reports["adaptive_shadow"]["kept"]


def test_baseline_is_real_gate_not_unconditional_acceptance():
    assert not ams.baseline(ams.Candidate("a", 0, "Gracias", "routine"))
    assert not ams.baseline(ams.Candidate("b", 0, "¿Dónde vivo?", "routine"))
    assert ams.baseline(ams.Candidate("c", 0, "El equipo eligió el método azul.", "decision"))


def test_invalid_corpus_rejects_duplicates_and_nonfuture_evidence():
    candidate = ams.Candidate("a", 0, "El equipo eligió azul.", "decision")
    with pytest.raises(ValueError, match="repeated"):
        ams.validate(ams.Corpus((candidate, candidate), (), 5))
    for task in (ams.Task(0, ("a",)), ams.Task(4, ("a",)), ams.Task(1, ("missing",))):
        with pytest.raises(ValueError, match="future evidence"):
            ams.validate(ams.Corpus((candidate,), (task,), 5))


def test_multi_evidence_task_metric_counts_loss_not_just_retrieval():
    a = ams.Candidate("a", 0, "El equipo eligió azul.", "decision")
    b = ams.Candidate("b", 0, "La tarea usa el módulo naranja.", "routine")
    corpus = ams.Corpus((a, b), (ams.Task(1, ("a", "b")),), 5)
    score = ams.metrics(corpus, {"a"}, {"a", "b"})
    assert score["required_kept"] == 1 and score["complete_tasks"] == 0
    assert score["additional_missing_vs_baseline"] == 1


def test_censored_feedback_does_not_learn_from_rejected_items():
    corpus = ams.generate(2901)
    report = ams.evaluate(corpus, 2901)
    assert report["arms"]["adaptive_shadow"]["kept"] < report["arms"]["permissive"]["kept"]
    assert all(row["matured"] == 0 for row in report["trace"][:4])
    assert sum(report["trace"][-1]["censored_support"].values()) < sum(report["trace"][-1]["shadow_support"].values())
