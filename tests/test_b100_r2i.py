import unittest
from scripts.b100_r2i import flip, score, suite


class Rotation(unittest.TestCase):
    def setUp(self):
        self.rows = list(suite())

    def test_perfect_reader(self):
        self.assertEqual(len(set(row[0] for row in self.rows)), 168)
        answers = [next(l for l, m in mapping if flip(m, rev) == gold)
                   for _, mapping, gold, rev in self.rows]
        result = score(self.rows, answers)
        self.assertTrue(result["passed"])
        self.assertEqual(result["stable"], 12)
        with self.assertRaises(ValueError):
            score(self.rows, answers[:-1])

    def test_degenerate_readers(self):
        for answers in (["C"]*168, [m[2][0] for _, m, _, _ in self.rows],
                        [next(l for l, v in m if v == 2) for _, m, _, _ in self.rows]):
            result = score(self.rows, answers)
            self.assertEqual(result["correct"], 42)
            self.assertFalse(result["passed"])
        self.assertEqual(score(self.rows, [[1]*4]*168)["correct"], 0)
