import unittest

from scripts.mam_s12_ledger import Claim, Ledger
from scripts.mam_s12_run import evaluate, fixtures, parse, write


class Provenance(unittest.TestCase):
    def setUp(self):
        self.db = Ledger("one")
        for key in ("x", "y"):
            self.db.add("one", Claim(key, key, "same observation"))
        self.db.add("one", Claim("all", "c", "joint", (("x", "y"),)))
        self.db.add("one", Claim("any", "d", "alternative", (("x",), ("y",))))
        self.db.add("one", Claim("neighbor", "e", "independent", related=("x",)))

    def stable(self, expected):
        for _ in range(5):
            self.db = Ledger.restore(self.db.snapshot())
            self.assertEqual(self.db.visible(), expected)

    def test_withdraw_source(self):
        self.db.retract("x")
        self.stable({"y", "any", "neighbor"})
        self.db.retract("y")
        self.stable({"neighbor"})

    def test_forget_fact_and_both_mentions(self):
        self.db.forget_fact("any", ["x", "y"])
        self.stable({"neighbor"})

    def test_no_revival(self):
        self.db.correct("x", Claim("new", "z", "changed"))
        self.db.retract("new")
        self.stable({"y", "any", "neighbor"})

    def test_cycle(self):
        self.db.add("one", Claim("loop", "q", "cycle", (("loop",),)))
        self.assertNotIn("loop", self.db.visible())

    def test_scope_and_missing(self):
        with self.assertRaises(ValueError):
            self.db.add("two", Claim("other", "q", "foreign"))
        self.db.add("one", Claim("broken", "q", "unknown", (("other",),)))
        with self.assertRaises(ValueError):
            self.db.visible()


class Contracts(unittest.TestCase):
    def setUp(self):
        self.rows = list(fixtures())
        self.gold = [g for _, g in self.rows]

    def test_oracle_and_abstention(self):
        self.assertEqual(len(self.rows), 24)
        self.assertTrue(evaluate(self.rows, self.gold)[1])
        db = write(*self.rows[0])
        self.assertEqual(len(db.pending()), 1)
        self.assertEqual(db.pending(), Ledger.restore(db.snapshot()).pending())

    def test_constant(self):
        a = [dict.fromkeys(g, "independent") for g in self.gold]
        counts, ok = evaluate(self.rows, a)
        self.assertFalse(ok)
        self.assertEqual(counts["misses"], 48)
        self.assertEqual(counts["damage"], 0)

    def test_wrong_event(self):
        values = [g.copy() for g in self.gold]
        x, y = self.rows[0][0]["candidates"]
        values[0][next(k for k, v in values[0].items() if v == x)] = y
        counts, ok = evaluate(self.rows, values)
        self.assertFalse(ok)
        for key in ("misses", "damage", "order_changes"):
            self.assertEqual(counts[key], 1)

    def test_malformed(self):
        for raw in ("{}", "[]", "bad", '{"a":1,"a":2}'):
            self.assertIsNone(parse(self.rows[0][0], {"text": raw, "finish": "stop"}))
        self.assertFalse(evaluate(self.rows, [None]*24)[1])
