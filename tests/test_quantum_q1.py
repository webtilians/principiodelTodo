import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional NumPy simulator")
class CircuitTest(unittest.TestCase):
    def test_dense_reference(self):
        from observatory.quantum_q1 import probabilities
        scores = np.array([0., .3, .7, -1., .9, .2, .8, -.1])
        b = np.pi / 8
        gate = np.cos(b) * np.eye(2) - 1j * np.sin(b) * np.array([[0, 1], [1, 0]])
        full = np.kron(gate, np.kron(gate, gate))
        expected = abs(full @ np.exp(-1j * scores)) ** 2 / 8
        np.testing.assert_allclose(probabilities(scores), expected, atol=1e-12)
        np.testing.assert_allclose(probabilities(scores, gamma=0), np.ones(8) / 8)

    def test_budget_and_exact(self):
        from observatory.quantum_q1 import run, sample_case, count, _render
        seed = 2026122000
        rows, values = sample_case(seed)
        results = list(run(seed))
        self.assertEqual(len(results), 9)
        for _, _, _, mask, size, utility, optimum, _, _ in results:
            picked = [i for i in range(10) if (mask >> i) & 1]
            self.assertEqual(size, count(_render(rows, picked)))
            self.assertLessEqual(size, 2000)
            self.assertEqual(utility, sum(values[i] for i in picked))
            self.assertLessEqual(utility, optimum)
