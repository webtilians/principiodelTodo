"""Offline Q4. Run python -m observatory.quantum_q4 output.csv."""
import csv
import itertools
import math
import random
import sys
from datetime import datetime, timezone

import numpy as np

from infinito3.adaptive_context import HEAD, PRETOKEN, _render
from observatory.mam_unified_contract import Claim, Original, resolve

SEEDS = range(2026122300, 2026122360)
FIELDS = ("seed n density budget length stress feasible optimum marginal local "
          "uniform blind graph uniform25 blind25 graph25").split()
HEAD_COST = len(PRETOKEN.findall(HEAD))


def ids(bits):
    return [i for i in range(bits.bit_length()) if bits & (1 << i)]


def size(rows, mask):
    return len(PRETOKEN.findall(_render(rows, ids(mask))))


def case(seed, n):
    rng = random.Random(seed*100+n)
    nodes = [(rng.randint(20, 60), rng.randint(180, 370), rng.randint(180, 370))
             for _ in range(n)]
    cycle = [(i, (i+1) % n) for i in range(n)]
    chords = [(i, j) for i, j in itertools.combinations(range(n), 2)
              if j-i not in (1, n-1)]
    rng.shuffle(chords)
    return nodes, [(i, j, rng.randint(40, 100)) for i, j in cycle + chords]


def fixture(nodes, length, stress):
    rows, proofs, weights = [], [], []
    for i, (w, a, b) in enumerate(nodes):
        conflict = stress and i < len(nodes)//2
        scope = ("q4", str(i))
        originals, claims = {}, []
        for k, length0 in enumerate((a, b)):
            key = str(2*i+k)
            now = datetime(2026, 12, 1+k, tzinfo=timezone.utc)
            value = "AB"[k]
            target = str(2*i) if k and not conflict else None
            action = "replace" if target else "assert"
            repeats = length0 if length == "long" else math.floor(.65*length0)
            text = f"{action} {target or '-'} {value}" + " x"*repeats
            rows.append((key, text))
            originals[key] = Original(key, scope, text, True, True)
            claims.append(Claim(key, scope, action, value, target, now, now,
                                0, len(text), text, True, True))
        result = resolve(claims, originals, scope, as_of=now, known_at=now,
                         coverage_certified=True)
        assert (result.status, result.value) == (("conflict", None) if conflict else ("active", "B"))
        assert set(result.evidence_ids) == set(originals)
        proofs.append(sum(1 << int(x) for x in result.evidence_ids))
        weights.append(w + 20*int(result.status == "conflict"))
    costs = [size(rows, proof)-HEAD_COST for proof in proofs]
    assert size(rows, sum(proofs)) == HEAD_COST + sum(costs)
    return rows, proofs, weights, costs


def probabilities(values):
    state = np.ones(len(values), complex)/np.sqrt(len(values))
    phase = np.exp(-1j*np.pi*values/200)
    for _ in range(2):
        state *= phase
        state = 2*state.mean() - state
    p = abs(state)**2
    assert abs(p.sum()-1) < 1e-10
    return p


def expectation(sorted_values, p, shots):
    cdf = np.cumsum(p)
    cdf[-1] = 1.
    return float(np.diff(np.r_[0., cdf**shots]) @ sorted_values)


def classical(n, edges, cost, score, budget):
    candidates = [1 << i for i in range(n)]
    bundles = candidates + [(1 << a) | (1 << b) for a, b, _ in edges]
    mask = 0
    while True:
        best, ratio = mask, 0
        for p in bundles:
            trial = mask | p
            if trial != mask and cost[trial] <= budget:
                delta = (score[trial]-score[mask])/(cost[trial]-cost[mask])
                if delta > ratio:
                    best, ratio = trial, delta
        if best == mask:
            break
        mask = best
    marginal = mask
    while True:
        trials = [(mask ^ a) for a in candidates]
        trials.extend(mask ^ a ^ b for a in candidates if a & mask
                      for b in candidates if not b & mask)
        best = max((x for x in trials if cost[x] <= budget),
                   key=lambda x: (score[x], -x), default=mask)
        if score[best] <= score[mask]:
            return marginal, mask
        mask = best


def run(seed, n):
    nodes, links = case(seed, n)
    masks = np.arange(1 << n)
    active = (masks[:, None] >> np.arange(n)) & 1
    for length in ("short", "long"):
        original_costs = None
        for stress in (0, 1):
            rows, proofs, weights, costs = fixture(nodes, length, stress)
            if original_costs is not None:
                assert costs == original_costs
            original_costs = costs
            cost = HEAD_COST + active @ costs
            for density, count in zip(("low", "medium", "high"), (n, n+n//2, len(links))):
                edges = links[:count]
                score = active @ weights
                blind = score.astype(float)
                for a, b, w in edges:
                    score += active[:, a]*active[:, b]*w
                    blind += (active[:, a]+active[:, b])*w/2
                for budget in (1500, 2000, 2500):
                    feasible = masks[cost <= budget]
                    order = feasible[np.argsort(score[feasible], kind="stable")]
                    values = score[order]
                    optimum = int(values[-1])
                    greedy, local = classical(n, edges, cost, score, budget)
                    for m in {greedy, local, int(order[-1])}:
                        used = sum(proofs[i] for i in ids(m))
                        assert size(rows, used) == cost[m] <= budget
                    assert score[greedy] <= score[local] <= optimum
                    k = len(order)
                    probs = (np.full(k, 1/k), probabilities(blind[order]), probabilities(values))
                    samples = [expectation(values, p, shots)/optimum
                               for shots in (16, math.ceil(k/4)) for p in probs]
                    assert all(0 <= x <= 1+1e-10 for x in samples)
                    yield (seed, n, density, budget, length, stress, k, optimum,
                           score[greedy]/optimum, score[local]/optimum, *samples)


if __name__ == "__main__":
    with open(sys.argv[1], "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        for seed in SEEDS:
            for n in (7, 10):
                writer.writerows(run(seed, n))
