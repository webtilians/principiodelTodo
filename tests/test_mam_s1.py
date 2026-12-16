import json
import unittest
from scripts.mam_s1 import FIXTURES, evaluate, flip, spans, suite, manifest
from scripts.mam_s1_dev import check


class Gate(unittest.TestCase):
    def setUp(self):
        self.rows = list(suite())
        self.answers = [["mock", "stop", next(l for l, v in mapping if flip(v, rev) == gold)]
                        for _, mapping, gold, rev in self.rows]
        self.parts = [["mock", "stop", json.dumps(FIXTURES[i:i+6])] for i in range(0, 24, 6)]

    def test_perfect(self):
        self.assertEqual(len(set(r[0] for r in self.rows)), 168)
        self.assertTrue(evaluate(self.rows, self.answers, self.parts)[1])
        self.assertEqual(len(set(" ".join(g) for g in FIXTURES)), 24)

    def test_invalid_letter_blocks_dev(self):
        self.answers[0][2] = "A: first only"
        with self.assertRaises(ValueError):
            check(dict(manifest=manifest(), answers=self.answers, extracts=self.parts))

    def test_wrong_semantics_and_truncation(self):
        self.answers[0][2] = "C"
        self.assertFalse(evaluate(self.rows, self.answers, self.parts)[1])
        self.parts[1][1] = "length"
        self.assertEqual(evaluate(self.rows, self.answers, self.parts)[0]["malformed"], 6)

    def test_boundaries(self):
        self.assertEqual(spans("one,  two", ["one,", "two"]), [(0, 4), (4, 9)])
        for bad in (["one"], ["two", "one"], ["one", ""], ["one", "too"]):
            with self.assertRaises(ValueError):
                spans("one two", bad)
        self.parts[0][2] = json.dumps([[" ".join(g)] for g in FIXTURES[:6]])
        self.assertEqual(evaluate(self.rows, self.answers, self.parts)[0]["boundary_error"], 6)
