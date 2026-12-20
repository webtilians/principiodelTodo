import pytest

np = pytest.importorskip("numpy")
from observatory import quantum_q3 as q


def test_dense_circuit():
    values = np.array([0, 60, 130, 170, 321])
    start = np.ones(5)/np.sqrt(5)
    reflection = 2*np.outer(start, start) - np.eye(5)
    phase = np.diag(np.exp(-1j*np.pi*values/200))
    target = np.linalg.matrix_power(reflection @ phase, 2) @ start
    np.testing.assert_allclose(q.probabilities(values), abs(target)**2, atol=1e-12)


def test_shared_evidence_and_calendar():
    for day, n in [(2, 9), (3, 11), (4, 14)]:
        rows, proofs = q.fixture(q.SEEDS[0], day)
        assert sum(p.bit_count() for p, _ in proofs[:7]) == n
        first, second = proofs[7][0], proofs[8][0]
        assert first & second == proofs[1][0]
        union = first | second
        sizes = [q.count(q._render(rows, [i])) - q.count(q.HEAD) for i in range(14)]
        assert q.cost(union, sizes) == (q.cost(first, sizes) + q.cost(second, sizes)
                                        - q.cost(proofs[1][0], sizes))
        assert q.score(1, proofs) == 0
        assert q.score(3, proofs) == proofs[0][1]


def test_all_snapshots():
    for seed in q.SEEDS:
        for day in (2, 3, 4):
            rows = list(q.run(seed, day))
            assert len(rows) == 13
            assert all(r[5] <= 2000 and r[6] <= r[7] for r in rows)
