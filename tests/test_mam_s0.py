import unittest
from scripts.mam_s0 import Claim, Ledger
from scripts.mam_s0_run import metrics, replay


class Retirement(unittest.TestCase):
    def test_derivation_is_not_association(self):
        claims = [Claim("fact", "s", 0, 5), Claim("other", "s", 5, 9, related=("fact",)),
                  Claim("copy", "t", 0, 1, derived_from=("fact",)),
                  Claim("summary", "u", 0, 1, derived_from=("copy",)),
                  Claim("old", "s", 9, 10, "superseded"),
                  Claim("unknown", "s", 10, 11, "unverified")]
        ledger = Ledger(claims)
        self.assertEqual(ledger.visible(), {"fact", "other", "copy", "summary"})
        ledger.retract("fact")
        ledger.retract("fact")
        for _ in range(5):
            ledger = Ledger.rebuild(claims, ledger.snapshot())
            self.assertEqual(ledger.visible(), {"other"})

    def test_invalid_claims(self):
        item = Claim("loop", "s", 0, 1, derived_from=("loop",))
        self.assertFalse(Ledger([item]).visible())
        with self.assertRaises(ValueError):
            Ledger([item, item])
        with self.assertRaises(KeyError):
            Ledger([item]).retract("missing")

    def test_mixed_and_replay(self):
        parents = [(0, 0, 0, 6, "abcdef", [(0, 3, "REMOVE"), (3, 6, "KEEP")])]
        parts = [(0, 0, 0, 3), (0, 0, 3, 6)]
        self.assertEqual(metrics(parents, parts, replay(parts, {parts[0]}), {0}),
                         (set(), set(), set()))
        result = metrics(parents, [(0, 0, 0, 6)], set(), {0})
        self.assertEqual(result, ({(0, 0, 3)}, set(), {0}))
