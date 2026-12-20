"""Offline Q1. See docs/QUANTUM_Q1_PROTOCOL.md. Requires NumPy."""
import csv
import random
import sys
from time import perf_counter_ns

import numpy as np

from infinito3.adaptive_context import PRETOKEN, _pack, _render

BUDGET = 2000


def count(text):
    return len(PRETOKEN.findall(text))


def sample_case(seed):
    rng = random.Random(seed)
    rows, values = [], []
    for i in range(10):
        rows.append((str(i), " x" * rng.randint(220, 720)))
        values.append(rng.randint(1, 100))
    return rows, values


def probabilities(scores, gamma=1., beta=np.pi / 8):
    """Apply the diagonal phase then each X rotation, least significant bit first."""
    size = len(scores)
    assert size > 0 and size & (size - 1) == 0
    state = np.exp(-1j * gamma * scores) / np.sqrt(size)
    for bit in range(size.bit_length() - 1):
        block = state.reshape(-1, 2, 1 << bit)
        block[:] = np.cos(beta) * block - 1j * np.sin(beta) * block[:, ::-1]
    probs = abs(state) ** 2
    assert abs(probs.sum() - 1) < 1e-10
    return probs


def run(seed):
    rows, values = sample_case(seed)
    indices = range(len(rows))

    def decode(mask):
        return [i for i in indices if mask & (1 << i)]

    def evaluate(mask):
        ids = decode(mask)
        if count(_render(rows, ids)) > BUDGET:
            return -1
        return sum(values[i] for i in ids)

    def report(method, rep, start, mask, feasible=''):
        elapsed = (perf_counter_ns() - start) / 1e6
        size = count(_render(rows, decode(mask)))
        assert size <= BUDGET
        return (seed, method, rep, mask, size, evaluate(mask), optimum, feasible, round(elapsed, 5))

    start = perf_counter_ns()
    utilities = np.array([evaluate(i) for i in range(1 << len(rows))])
    best = int(utilities.argmax())
    optimum = int(utilities[best])
    yield report('exact', 0, start, best)

    for method in ('pack', 'density'):
        start = perf_counter_ns()
        ranks = [v / count(_render(rows, [i])) if method == 'density' else v
                 for i, v in enumerate(values)]
        order = sorted(indices, key=ranks.__getitem__, reverse=True)
        picked = _pack(rows, order, count, BUDGET)
        yield report(method, 0, start, sum(1 << i for i in picked))

    for rep in range(3):
        for arm, method in enumerate(('uniform', 'qaoa')):
            start = perf_counter_ns()
            rng = np.random.default_rng([seed, rep, arm])
            if arm:
                table = np.array([evaluate(i) for i in range(1 << len(rows))])
                probs = probabilities(np.where(table < 0, -1., table / 100))
                draws = rng.choice(len(table), 64, p=probs)
                scores = table[draws]
            else:
                draws = rng.integers(1 << len(rows), size=64)
                scores = np.array([evaluate(i) for i in draws])
            mask = int(draws[scores.argmax()]) if scores.max() >= 0 else 0
            yield report(method, rep, start, mask, int(sum(scores >= 0)))


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('seed method rep mask size utility optimum feasible_draws ms'.split())
    for case in range(2026122000, 2026122030):
        writer.writerows(run(case))
