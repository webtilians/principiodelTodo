"""AMS-DEV: adaptive memory admission, a synthetic shadow-only experiment.

No user memory, credentials, model API, or production write. All candidates remain
available for offline scoring; a rejected candidate is only a simulated decision.
Future task evidence is a synthetic utility proxy, not a claim of real-world usefulness.
Run: python -m observatory.adaptive_memory_selection --seed 2901
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from src.infinito3.memory import RuleBasedMemoryGate

HORIZON = 3  # episodes; feedback cannot be used until the full horizon expires
MIN_SUPPORT = 8
THRESHOLD = 0.30
CATEGORIES = ("decision", "constraint", "status", "routine", "idea", "correction")
PROTECTED = {"decision", "correction"}
DEV_SEEDS = (2901, 2902, 2903)


@dataclass(frozen=True)
class Candidate:
    id: str
    episode: int
    text: str
    category: str
    explicit_save: bool = False
    # Only pre-admission fields. No outcome, future query or label is available here.


@dataclass(frozen=True)
class Task:
    episode: int
    required: tuple[str, ...]


@dataclass(frozen=True)
class Corpus:
    candidates: tuple[Candidate, ...]
    tasks: tuple[Task, ...]
    episodes: int


def generate(seed: int, episodes: int = 60, width: int = 12) -> Corpus:
    """Synthetic worlds with delayed queries and a distribution shift halfway through.

    Category is observable at admission; probability of subsequent demand is not.
    Use fresh independent evidence IDs. Never represent these generated tasks as real use.
    """
    if episodes <= HORIZON or width < 1:
        raise ValueError("need more than the feedback horizon and a positive width")
    rng = random.Random(seed)
    candidates = []
    by_due = defaultdict(list)
    templates = {
        "decision": "El equipo eligió el método {v} para el módulo {p}.",
        "constraint": "El módulo {p} requiere la condición {v} para completarse.",
        "status": "El módulo {p} tiene el estado {v} esta semana.",
        "routine": "El equipo comentó la operación {v} del módulo {p}.",
        "idea": "El equipo considera la opción {v} para el módulo {p}.",
        "correction": "El dato correcto del módulo {p} es {v}, no el anterior.",
    }
    before = dict(zip(CATEGORIES, (.80, .60, .30, .08, .18, .65)))
    after = dict(zip(CATEGORIES, (.65, .45, .18, .48, .65, .70)))
    for episode in range(episodes):
        for index in range(width):
            category = rng.choice(CATEGORIES)
            identifier = f"e{episode:03d}-{index:02d}"
            explicit = rng.random() < .06
            candidate = Candidate(identifier, episode,
                                  templates[category].format(v=rng.randrange(1000, 10000), p=rng.randrange(1, 31)),
                                  category, explicit)
            candidates.append(candidate)
            probability = (before if episode < episodes // 2 else after)[category]
            if rng.random() < probability:
                due = episode + rng.randint(1, HORIZON)
                by_due[due].append(identifier)
    tasks = []
    for due, ids in sorted(by_due.items()):
        rng.shuffle(ids)
        # A task can require several memories; one missing item makes it incomplete.
        for start in range(0, len(ids), 3):
            tasks.append(Task(due, tuple(ids[start:start + 3])))
    return Corpus(tuple(candidates), tuple(tasks), episodes)


def validate(corpus: Corpus) -> None:
    if type(corpus.episodes) is not int or corpus.episodes <= HORIZON:
        raise ValueError("invalid episode count")
    seen = {}
    for candidate in corpus.candidates:
        if (candidate.id in seen or candidate.category not in CATEGORIES
                or not 0 <= candidate.episode < corpus.episodes):
            raise ValueError("invalid or repeated candidate")
        seen[candidate.id] = candidate.episode
    for task in corpus.tasks:
        if not task.required or len(set(task.required)) != len(task.required):
            raise ValueError("invalid task evidence")
        for identifier in task.required:
            if identifier not in seen or not 1 <= task.episode - seen[identifier] <= HORIZON:
                raise ValueError("future evidence must follow admission within horizon")


class AdaptiveGate:
    """Simple auditable beta-binomial utility estimator, no hidden model training."""
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])

    def score(self, candidate: Candidate) -> float:
        positive, total = self.counts.get(candidate.category, (0, 0))
        return (positive + 1) / (total + 2)

    def keep(self, candidate: Candidate) -> bool:
        if candidate.explicit_save or candidate.category in PROTECTED:
            return True
        _, total = self.counts.get(candidate.category, (0, 0))
        return total < MIN_SUPPORT or self.score(candidate) >= THRESHOLD

    def observe(self, candidate: Candidate, useful: bool) -> None:
        count = self.counts[candidate.category]
        count[0] += int(useful)
        count[1] += 1


def baseline(candidate: Candidate) -> bool:
    # Actual production text gate, not an invented selective baseline.
    # Metadata-bearing MCP remember has a different path; see protocol.
    return RuleBasedMemoryGate().evaluate(candidate.text).should_store


def metrics(corpus: Corpus, kept: set[str], eligible: set[str]) -> dict:
    required = {identifier for task in corpus.tasks for identifier in task.required}
    useful = required & kept
    eligible_useful = required & eligible
    selected = [c for c in corpus.candidates if c.id in kept]
    protected = {c.id for c in corpus.candidates if c.explicit_save or c.category in PROTECTED} & eligible
    by_category = {}
    for category in CATEGORIES:
        ids = {c.id for c in corpus.candidates if c.category == category}
        demand = required & ids
        by_category[category] = {"candidates": len(ids), "kept": len(ids & kept),
                                 "required": len(demand), "missing": len(demand - kept)}
    return {
        "kept": len(kept), "stored_utf8_bytes": sum(len(c.text.encode("utf-8")) for c in selected),
        "required": len(required), "required_kept": len(useful),
        "missing_required": len(required - kept),
        "additional_missing_vs_baseline": len(eligible_useful - kept),
        "no_observed_demand_kept": len(kept - required),
        "complete_tasks": sum(set(t.required) <= kept for t in corpus.tasks),
        "total_tasks": len(corpus.tasks), "protected_missing": len(protected - kept),
        "by_category": by_category,
    }


def evaluate(corpus: Corpus, seed: int) -> dict:
    """Prequential scoring: feedback arrives after the full observation horizon.

    Shadow arm learns labels for all eligible candidates because nothing is actually deleted.
    Retained-only arm exposes the selection-feedback bias of a real admission policy.
    Random matched arm retains the same number as shadow per episode, preserving protected
    memories. It is a retrospective count-matched control, not a deployable scheduler.
    """
    validate(corpus)
    by_episode = defaultdict(list)
    for candidate in corpus.candidates:
        by_episode[candidate.episode].append(candidate)
    eligible = {c.id for c in corpus.candidates if baseline(c)}
    # Determine the label from task demand, never from selection or retrieval success.
    demanded = {identifier for task in corpus.tasks for identifier in task.required}
    shadow, censored = AdaptiveGate(), AdaptiveGate()
    kept_shadow, kept_censored, matched = set(), set(), set()
    rng = random.Random(seed ^ 0xA55A)
    trace = []
    for episode in range(corpus.episodes):
        # At the START of an episode only prior episodes' completed feedback is available.
        # A candidate at t can be used to train at t+HORIZON+1, never sooner.
        matured = by_episode.get(episode - HORIZON - 1, [])
        for item in matured:
            if item.id in eligible:
                shadow.observe(item, item.id in demanded)
                if item.id in kept_censored:
                    censored.observe(item, item.id in demanded)
        batch = [c for c in by_episode[episode] if c.id in eligible]
        selected = {c.id for c in batch if shadow.keep(c)}
        selected_censored = {c.id for c in batch if censored.keep(c)}
        protected = {c.id for c in batch if c.explicit_save or c.category in PROTECTED}
        remaining = sorted(c.id for c in batch if c.id not in protected)
        matched.update(protected | set(rng.sample(remaining, len(selected) - len(protected))))
        kept_shadow.update(selected)
        kept_censored.update(selected_censored)
        trace.append({"episode": episode, "matured": len(matured), "eligible": len(batch),
                      "shadow_kept": sorted(selected), "censored_kept": sorted(selected_censored),
                      "shadow_support": {k: v[1] for k, v in sorted(shadow.counts.items())},
                      "censored_support": {k: v[1] for k, v in sorted(censored.counts.items())}})
    arms = {"permissive": eligible, "adaptive_shadow": kept_shadow,
            "adaptive_retained_only": kept_censored, "random_matched": matched}
    reports = {name: metrics(corpus, kept, eligible) for name, kept in arms.items()}
    return {"seed": seed, "synthetic": True, "horizon": HORIZON, "threshold": THRESHOLD,
            "min_support": MIN_SUPPORT, "arms": reports, "trace": trace}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append")
    args = parser.parse_args(argv)
    seeds = args.seed or DEV_SEEDS
    print(json.dumps({"phase": "DEV", "runs": [evaluate(generate(s), s) for s in seeds]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
