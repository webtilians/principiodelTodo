"""Offline Q3. See docs/QUANTUM_Q3_PROTOCOL.md."""
import csv
import random
import sys
from datetime import datetime, timezone
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

from infinito3.adaptive_context import HEAD, PRETOKEN, _pack, _render
from observatory.mam_unified_contract import Claim, Original, resolve

SEEDS = range(2026122200, 2026122230)
CLOCKS = [(2, 2), (2, 2), (2, 3), (3, 2), (2, 4), (4, 2), (4, 4)]
LINKS = [(i, (i+1) % 7) for i in range(7)] + [(0, 2), (0, 4), (2, 5)]
ARMS = ("uniform", "blind", "graph")
FIELDS = "seed day method rep mask size score optimum edges ms".split()


def date(day):
    return datetime(2026, 12, day, tzinfo=timezone.utc)


def count(text):
    return len(PRETOKEN.findall(text))


def ids(mask):
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]


def fixture(seed, day):
    rng = random.Random(seed)
    rows, proofs = [], []
    for i, (received, effective) in enumerate(CLOCKS):
        weight = rng.randint(20, 60)
        scope = ("lab", str(seed), str(i))
        originals, claims = {}, []
        for k in range(2):
            key = str(len(rows))
            action = ("assert", "replace", "revoke")[i % 3] if k else "assert"
            value = None if action == "revoke" else ("B" if k else "A")
            target = str(2*i) if action != "assert" else None
            text = f"{action} {target or '-'} {value or '-'}" + " x" * rng.randint(180, 370)
            rows.append((key, text))
            originals[key] = Original(key, scope, text, True, True)
            claims.append(Claim(key, scope, action, value, target,
                                date(received if k else 1), date(effective if k else 1),
                                0, len(text), text, True, True))
        result = resolve(claims, originals, scope, as_of=date(day), known_at=date(day),
                         coverage_certified=True)
        changed = i < {2: 2, 3: 4, 4: 7}[day]
        expected = [("conflict", None), ("active", "B"), ("revoked", None),
                    ("conflict", None), ("active", "B"), ("revoked", None),
                    ("conflict", None)][i] if changed else ("active", "A")
        assert (result.status, result.value) == expected
        mask = sum(1 << int(key) for key in result.evidence_ids)
        assert mask == (3 if changed else 1) << (2*i)
        proofs.append((mask, weight))
    for a, b in LINKS:
        proofs.append((proofs[a][0] | proofs[b][0], rng.randint(40, 100)))
    return rows, proofs


def score(mask, proofs):
    return sum(w for p, w in proofs if mask & p == p)


def cost(mask, sizes):
    return sum(sizes[i] for i in ids(mask))


def greedy(proofs, sizes, budget, marginal):
    mask = 0
    if not marginal:
        for p, _ in sorted(proofs, key=lambda x: -x[1]/cost(x[0], sizes)):
            if cost(mask | p, sizes) <= budget:
                mask |= p
        return mask
    while True:
        best, ratio = mask, 0
        base = score(mask, proofs)
        for p, _ in proofs:
            extra = cost(p & ~mask, sizes)
            if extra and extra <= budget:
                gain = (score(mask | p, proofs) - base) / extra
                if gain > ratio:
                    best, ratio = mask | p, gain
        if best == mask:
            return mask
        budget -= cost(best & ~mask, sizes)
        mask = best


def feasible(proofs, sizes, budget):
    for bits in range(128):
        mask = sum(proofs[i][0] for i in ids(bits))
        if cost(mask, sizes) <= budget:
            yield mask


def probabilities(values):
    state = np.ones(len(values), complex) / np.sqrt(len(values))
    phase = np.exp(-1j*np.pi*np.asarray(values)/200)
    for _ in range(2):
        state *= phase
        state = 2*state.mean() - state
    p = abs(state)**2
    assert abs(p.sum()-1) < 1e-10
    return p


def sample(arm, proofs, sizes, budget, seed, day, rep):
    masks = list(feasible(proofs, sizes, budget))
    u = np.random.default_rng([seed, day, rep]).random(16)
    if arm == "uniform":
        indices = (u*len(masks)).astype(int)
    else:
        phase = proofs
        if arm == "blind":
            phase = [(p, w + sum(v/2 for edge, v in proofs[7:] if edge & p))
                     for p, w in proofs[:7]]
        cdf = probabilities([score(m, phase) for m in masks]).cumsum()
        cdf[-1] = 1
        indices = np.searchsorted(cdf, u, side="right")
    return max((masks[i] for i in indices), key=lambda m: score(m, proofs))


def audit(rows, proofs, visible):
    # Independent item-level enumeration including incomplete evidence.
    masks = np.array([0])
    sizes = np.array([count(HEAD)])
    for i in ids(visible):
        masks = np.concatenate((masks, masks | (1 << i)))
        sizes = np.concatenate((sizes, sizes + count(_render(rows, [i])) - count(HEAD)))
    masks = masks[sizes <= 2000]
    complete = [(masks & p) == p for p, _ in proofs[:7]]
    values = sum(complete[i]*proofs[i][1] for i in range(7))
    for j, (a, b) in enumerate(LINKS):
        values += (complete[a] & complete[b])*proofs[j+7][1]
    return int(values.max())


def run(seed, day):
    rows, proofs = fixture(seed, day)
    visible = sum(p for p, _ in proofs[:7])
    sizes = [count(_render(rows, [i])) - count(HEAD) for i in range(14)]
    budget = 2000 - count(HEAD)

    def record(method, mask, rep=0):
        ms = (perf_counter_ns()-start)/1e6
        size = count(_render(rows, ids(mask)))
        assert not mask & ~visible and size <= 2000
        assert size == count(HEAD) + cost(mask, sizes)
        points = score(mask, proofs)
        assert points <= optimum
        edges = sum(mask & p == p for p, _ in proofs[7:])
        return seed, day, method, rep, mask, size, points, optimum, edges, round(ms, 6)

    start = perf_counter_ns()
    exact = max(feasible(proofs, sizes, budget), key=lambda m: score(m, proofs))
    optimum = score(exact, proofs)
    yield record("exact", exact)
    assert optimum == audit(rows, proofs, visible)
    start = perf_counter_ns()
    ranks = {i: sum(w/p.bit_count() for p, w in proofs if p & (1 << i))/sizes[i]
             for i in ids(visible)}
    picked = _pack(rows, sorted(ranks, key=ranks.get, reverse=True), count, 2000)
    yield record("split", sum(1 << i for i in picked))
    for name in ("static", "marginal"):
        start = perf_counter_ns()
        yield record(name, greedy(proofs, sizes, budget, name == "marginal"))
    for rep in range(3):
        for arm in ARMS:
            start = perf_counter_ns()
            yield record(arm, sample(arm, proofs, sizes, budget, seed, day, rep), rep)


def summary(data):
    by_seed = {}
    for arm in ("exact", "split", "static", "marginal", *ARMS):
        rows = [r for r in data if r[2] == arm]
        ratio = lambda r: r[6]/r[7]
        by_seed[arm] = [mean(ratio(r) for r in rows if r[0] == s) for s in SEEDS]
        print(arm, *(round(100*mean(ratio(r) for r in rows if not d or r[1] == d), 3)
                     for d in (0, 2, 3, 4)), sum(r[6] == r[7] for r in rows),
              round(mean(r[8] for r in rows), 3), median(r[9] for r in rows))
    for a, b in [("graph", x) for x in ("uniform", "blind", "static", "marginal")] + [
            ("marginal", "static")]:
        diff = [x-y for x, y in zip(by_seed[a], by_seed[b])]
        print(a, b, round(100*mean(diff), 4), sum(x > 0 for x in diff),
              diff.count(0), sum(x < 0 for x in diff))
    print(len(data), max(r[5] for r in data))


if __name__ == "__main__":
    data = [r for seed in SEEDS for day in (2, 3, 4) for r in run(seed, day)]
    summary(data)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(FIELDS)
            writer.writerows(data)
