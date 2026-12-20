import itertools

import pytest

np = pytest.importorskip("numpy")
from observatory import quantum_q4 as q


def test_dense_and_best_of_two():
    values = np.array([0, 60, 60, 170, 321])
    start = np.ones(5)/np.sqrt(5)
    reflection = 2*np.outer(start, start) - np.eye(5)
    phase = np.diag(np.exp(-1j*np.pi*values/200))
    target = np.linalg.matrix_power(reflection @ phase, 2) @ start
    p = q.probabilities(values)
    np.testing.assert_allclose(p, abs(target)**2, atol=1e-12)
    assert q.expectation(values, p, 2) == pytest.approx(sum(
        max(a, b)*pa*pb for a, pa in zip(values, p) for b, pb in zip(values, p)))


def audit(seed, n, results):
    nodes, links = q.case(seed, n)
    assert len({tuple(sorted((i, j))) for i, j, _ in links}) == n*(n-1)//2
    for length in ("short", "long"):
        rows, _, _, _ = q.fixture(nodes, length, 0)
        costs = [q.size(rows, 3 << (2*i))-q.HEAD_COST for i in range(n)]
        groups = [set(group) for k in range(n+1)
                  for group in itertools.combinations(range(n), k)]
        for d, limit in zip(("low", "medium", "high"), (n, n+n//2, len(links))):
            answers = []
            for group in groups:
                cost = q.HEAD_COST + sum(costs[i] for i in group)
                value = sum(nodes[i][0] for i in group)
                value += sum(w for a, b, w in links[:limit] if a in group and b in group)
                answers.append((cost, value, 20*len(group.intersection(range(n//2)))))
            for r in results:
                if r[2] == d and r[4] == length:
                    feasible = [v+r[5]*bonus for c, v, bonus in answers if c <= r[3]]
                    assert (len(feasible), max(feasible)) == (r[6], r[7])


@pytest.mark.parametrize("n", [7, 10])
def test_control(n):
    rows = list(q.run(q.SEEDS[0], n))
    assert len(rows) == 36
    audit(q.SEEDS[0], n, rows)
