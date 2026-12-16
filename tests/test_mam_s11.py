import json
import unittest
from scripts.mam_s11 import FIXTURES, MEANINGS, decode, evaluate, suite


def response(v):
    return ["mock", "stop", json.dumps(v)]


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.rows = suite()
        opt, binary, context, _ = self.rows
        self.answers = [
            [response(dict(letter=next(l for l, m in mapping if m == gold), text=MEANINGS[gold]))
             for _, mapping, gold in opt],
            [response(gold) for _, gold in binary],
            [response(gold) for _, gold in context],
            [response(FIXTURES[i:i+6]) for i in range(0, 24, 6)]]

    def test_population(self):
        self.assertEqual([len(x) for x in self.rows], [168, 24, 24, 4])
        self.assertEqual(len({r[0] for group in self.rows[:3] for r in group}), 216)
        self.assertTrue(evaluate(self.rows, self.answers)[1])

    def test_invalid_contracts(self):
        mapping = self.rows[0][0][1]
        for raw in ['{"letter":"A","letter":"B","text":"second only"}',
                    '{"letter":"A","text":"both"}', 'true', '42']:
            self.assertIsNone(decode(["mock", "stop", raw], mapping))
        for v in ("true", 1, None, {}):
            self.assertIsNone(decode(response(v)))

    def test_fail_closed(self):
        for group in self.answers:
            group[0][1] = "length"
            self.assertFalse(evaluate(self.rows, self.answers)[1])
            group[0][1] = "stop"
        self.answers[2][1] = response(True)
        counts, ok = evaluate(self.rows, self.answers)
        self.assertFalse(ok)
        self.assertEqual(counts["context"]["damage"], 1)
