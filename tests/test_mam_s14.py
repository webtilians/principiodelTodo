import json
import unittest
from scripts.mam_s14_run import panel, evaluate, decode


def mock(row, key):
    quote = None
    if key:
        event = next(e for e in row["events"] if e["id"] == key)
        quote = next(event[f] for f in ("venue", "day") if event[f] in row["update"])
    return dict(text=json.dumps(dict(id=key, quote=quote)), finish="stop")


class Protection(unittest.TestCase):
    def test_population(self):
        rows, _ = panel("fresh")
        self.assertEqual(len(set(k for k, _, _ in rows)), 192)
        answers = [mock(r, g) for _, r, g in rows]
        self.assertTrue(evaluate(rows, {}, answers)[2])
        answers[0]["finish"] = "length"
        self.assertFalse(evaluate(rows, {}, answers)[2])

    def test_no_net_substitution(self):
        rows, prior = panel("old")
        perfect = [mock(r, g) for _, r, g in rows]
        self.assertTrue(evaluate(rows, prior, perfect)[2])
        idx = next(j for j, (k, r, g) in enumerate(rows) if k == (0, False, "left"))
        perfect[idx] = mock({}, None)
        counts, _, passed = evaluate(rows, prior, perfect)
        self.assertFalse(passed)
        self.assertEqual(counts["fixed"], 6)
        self.assertEqual(counts["lost"], 1)
        self.assertEqual(counts["new_order_loss"], 1)
        self.assertEqual(counts["lost_flip"], 1)

    def test_shared_location_and_conflict(self):
        rows, _ = panel("fresh")
        for k, row, _ in rows:
            if k[2] in ("shared", "conflict"):
                answer = mock(row, row["events"][0]["id"])
                self.assertEqual(decode(row, answer)[2], "blocked")
