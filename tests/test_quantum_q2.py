import pytest

np = pytest.importorskip("numpy")
from observatory import quantum_q2 as q


def test_dense_reflection():
    values = np.array([0, 40, 85, 100, 150])
    uniform = np.ones(5) / np.sqrt(5)
    mixer = 2 * np.outer(uniform, uniform) - np.eye(5)
    phase = np.diag(np.exp(-1j * np.pi * values / 150))
    expected = np.linalg.matrix_power(mixer @ phase, 2) @ uniform
    np.testing.assert_allclose(q.probabilities(values), abs(expected)**2, atol=1e-12)


def test_proof_integrity():
    rows, bundles = q.fixture(q.SEEDS[0])
    assert len(rows) == 12
    assert [b.bit_count() for b, _ in bundles] == [2]*4 + [1]*4
    for b, w in bundles:
        assert q.score(b, bundles) == w
        assert q.score(b & (b-1), bundles) == 0


def test_budget_and_agreement():
    for seed in q.SEEDS:
        results = list(q.run(seed))
        assert len(results) == 13
        assert results[0][5] == results[1][5]
        for r in results:
            assert r[4] <= 2000 and r[5] <= r[6]
            if r[1] in ("dp", "grouped"):
                assert not r[8]
