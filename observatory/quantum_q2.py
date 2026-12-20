"""Synthetic MAM evidence packing. See docs/QUANTUM_Q2_PROTOCOL.md."""
import csv
import random
import sys
from datetime import datetime, timezone
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

from infinito3.adaptive_context import HEAD, PRETOKEN, _pack, _render
from observatory.mam_unified_contract import Claim, Original, resolve

BUDGET = 2000
SEEDS = range(2026122100, 2026122130)
ARMS = ("uniform", "blind", "mam")


def count(text):
    return len(PRETOKEN.findall(text))


def fixture(seed):
    rng = random.Random(seed)
    rows, bundles = [], []
    for j, kind in enumerate(("replace", "revoke", "conflict", "same") + ("single",) * 4):
        weight = rng.randint(40, 100)
        scope = ("lab", str(seed), str(j))
        claims, originals = [], {}
        first = str(len(rows))
        for k in range(1 if kind == "single" else 2):
            key = str(len(rows))
            now = datetime(2026, 12, 1 + k, tzinfo=timezone.utc)
            target = first if k and kind in ("replace", "revoke") else None
            action = kind if target else "assert"
            value = "B" if k and kind != "same" else "A"
            if action == "revoke":
                value = None
            text = f"{action} {target or '-'} {value or '-'}" + " x" * rng.randint(180, 480)
            rows.append((key, text))
            originals[key] = Original(key, scope, text, True, True)
            claims.append(Claim(key, scope, action, value, target, now, now,
                                0, len(text), text, True, True))
        result = resolve(claims, originals, scope, as_of=now, known_at=now,
                         coverage_certified=True)
        expected = {"revoke": "revoked", "conflict": "conflict"}.get(kind, "active")
        assert result.status == expected and set(result.evidence_ids) == set(originals)
        bundles.append((sum(1 << int(i) for i in result.evidence_ids), weight))
    return rows, bundles


def ids(mask):
    return [i for i in range(12) if mask & (1 << i)]


def score(mask, bundles):
    return sum(w for b, w in bundles if mask & b == b)


def dp(groups, capacity):
    best = [(0, 0)] * (capacity + 1)
    for mask, weight, cost in groups:
        for i in range(capacity, cost - 1, -1):
            value, prev = best[i - cost]
            if value + weight > best[i][0]:
                best[i] = value + weight, prev | mask
    return best[-1][1]


def probabilities(values):
    state = np.ones(len(values), dtype=complex) / np.sqrt(len(values))
    phase = np.exp(-1j * np.pi * values / 150)
    for _ in range(2):
        state *= phase
        state = 2 * state.mean() - state
    p = abs(state) ** 2
    assert abs(p.sum() - 1) < 1e-10
    return p


def feasible(costs, capacity):
    masks = np.arange(4096)
    costs_all = sum(((masks >> i) & 1) * cost for i, cost in enumerate(costs))
    return masks[costs_all <= capacity]


def sample(arm, costs, capacity, bundles, split, seed, rep):
    masks = feasible(costs, capacity)
    u = np.random.default_rng([seed, rep]).random(64)
    if arm == "uniform":
        draws = masks[(u * len(masks)).astype(int)]
    else:
        if arm == "mam":
            values = sum(((masks & b) == b) * w for b, w in bundles)
        else:
            values = sum(((masks >> i) & 1) * w for i, w in enumerate(split))
        cdf = probabilities(values).cumsum()
        cdf[-1] = 1.
        draws = masks[np.searchsorted(cdf, u, side="right")]
    return max(map(int, draws), key=lambda m: score(m, bundles))


def run(seed):
    rows, bundles = fixture(seed)
    head = count(HEAD)
    capacity = BUDGET - head
    costs = [count(_render(rows, [i])) - head for i in range(12)]
    split = [next(w / b.bit_count() for b, w in bundles if b & (1 << i)) for i in range(12)]
    groups = [(b, w, sum(costs[i] for i in ids(b))) for b, w in bundles]

    def record(method, mask, rep=0):
        ms = (perf_counter_ns() - start) / 1e6
        size = count(_render(rows, ids(mask)))
        assert size <= BUDGET
        if mask:
            assert size == head + sum(costs[i] for i in ids(mask))
        pairs = [b for b, _ in bundles if b.bit_count() == 2]
        complete = sum(mask & b == b for b in pairs)
        partial = sum((mask & b).bit_count() == 1 for b in pairs)
        return (seed, method, rep, mask, size, score(mask, bundles), optimum,
                complete, partial, round(ms, 6))

    start = perf_counter_ns()
    valid = (m for m in range(4096) if sum(costs[i] for i in ids(m)) <= capacity)
    exact = max(valid, key=lambda m: score(m, bundles))
    optimum = score(exact, bundles)
    yield record("exact", exact)
    start = perf_counter_ns()
    optimal = dp(groups, capacity)
    result = record("dp", optimal)
    assert result[5] == optimum
    yield result
    start = perf_counter_ns()
    order = sorted(range(12), key=lambda i: -split[i] / costs[i])
    picked = _pack(rows, order, count, BUDGET)
    yield record("split", sum(1 << i for i in picked))
    start = perf_counter_ns()
    mask, left = 0, capacity
    for b, w, cost in sorted(groups, key=lambda g: -g[1] / g[2]):
        if cost <= left:
            mask |= b
            left -= cost
    yield record("grouped", mask)
    for rep in range(3):
        for arm in ARMS:
            start = perf_counter_ns()
            yield record(arm, sample(arm, costs, capacity, bundles, split, seed, rep), rep)


def summary(rows):
    results = {}
    for method in (*ARMS, "split", "grouped", "dp", "exact"):
        group = [r for r in rows if r[1] == method]
        ratios = [mean(r[5]/r[6] for r in group if r[0] == seed) for seed in SEEDS]
        results[method] = ratios
        print(method, round(100 * mean(ratios), 4), sum(r[5] == r[6] for r in group),
              round(mean(r[7] for r in group), 3), round(mean(r[8] for r in group), 3),
              median(r[9] for r in group))
    for a, b in [("mam", x) for x in ("uniform", "blind", "grouped")] + [("grouped", "split")]:
        differences = [x-y for x, y in zip(results[a], results[b])]
        print(a, b, round(100 * mean(differences), 4), sum(d > 0 for d in differences),
              differences.count(0))
    print(len(rows), max(r[4] for r in rows))


if __name__ == "__main__":
    data = [row for seed in SEEDS for row in run(seed)]
    if "--summary" in sys.argv:
        summary(data)
    else:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow("seed method rep mask size utility optimum complete partial ms".split())
        out.writerows(data)
