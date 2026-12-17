import json
import unittest

from scripts.mam_s13_cases import fixtures
from scripts.mam_s13_run import literal, prompt, resolve, score


def mock(key=None, quote=None):
    return {"text": json.dumps(dict(id=key, quote=quote)), "finish": "stop"}


class Attribution(unittest.TestCase):
    def setUp(self):
        self.rows = list(fixtures())
        self.answers = {}
        for k, row, gold in self.rows:
            names = {e["id"]: e["venue"] for e in row["events"]}
            self.answers[k] = mock(gold, names.get(gold))

    def test_population_and_perfect(self):
        self.assertEqual(len(self.rows), 144)
        self.assertEqual(len(self.answers), 144)
        results, _ = score(self.rows, self.answers)
        self.assertTrue(results["checked"][1])
        self.assertEqual(results["checked"][0]["perfect"], 12)
        self.assertEqual(results["literal"][0]["damage"], 24)
        self.assertFalse(results["literal"][1])

    def test_constant(self):
        results, _ = score(self.rows, dict.fromkeys(self.answers, mock()))
        self.assertEqual(results["checked"][0]["miss"], 48)
        self.assertFalse(results["checked"][1])

    def test_conflict_and_bad_quote(self):
        _, row, _ = self.rows[5]
        e = row["events"][0]
        self.assertIsNone(literal(row))
        self.assertEqual(resolve(row, mock(e["id"], e["venue"]))[2], "blocked")
        _, row, gold = self.rows[3]
        self.assertEqual(resolve(row, mock(gold, "wrong"))[2], "blocked")
        self.assertNotEqual(prompt(row), prompt(row, mock()["text"]))

    def test_invalid_is_not_abstention(self):
        key, row, _ = self.rows[0]
        for text in ['{}', 'null', '{"id":null,"id":null,"quote":null}', '[]']:
            self.assertEqual(resolve(row, dict(text=text, finish="stop"))[2], "invalid")
        self.answers[key]["finish"] = "length"
        self.assertFalse(score(self.rows, self.answers)[0]["checked"][1])

    def test_unrelated_literal_can_fool_guard(self):
        k, row, _ = self.rows[2]
        e = next(e for e in row["events"] if e["id"] == literal(row))
        self.answers[k] = mock(e["id"], e["venue"])
        results, _ = score(self.rows, self.answers)
        self.assertEqual(results["checked"][0]["damage"], 1)
        self.assertFalse(results["checked"][1])
