import json
import unittest

from scripts import b100_r2j as r2j
from scripts.b100_r2i import MEANINGS, flip


def reply(letter, text, finish="stop", **extra):
    return {"finish": finish, "content": json.dumps({"letter": letter, "text": text}),
            "refusal": None, "tokens": [200, 12], **extra}


def perfect(rows):
    out = []
    for _, mapping, expected, reverse in rows:
        letter = next(l for l, m in mapping if flip(m, reverse) == expected)
        meaning = next(m for l, m in mapping if l == letter)
        out.append(reply(letter, MEANINGS[meaning]))
    return out


class Suite(unittest.TestCase):
    def setUp(self):
        self.rows = list(r2j.suite_a()) + list(r2j.suite_b())

    def test_sizes_and_uniqueness(self):
        self.assertEqual(len(self.rows), 504)
        self.assertEqual(len({r[0] for r in self.rows}), 504)
        self.assertEqual(len(list(r2j.suite_a())), 168)
        self.assertEqual(len(list(r2j.suite_b())), 336)

    def test_part_a_only_changes_the_instruction(self):
        from scripts.b100_r2i import suite
        for (old, *rest_old), (new, *rest_new) in zip(suite(), r2j.suite_a(), strict=True):
            self.assertEqual(rest_old, rest_new)
            self.assertEqual(new, old.replace("Choose one answer.", r2j.INSTRUCTION)[:-len("\nAnswer:")])
            self.assertNotIn("Answer:", new)

    def test_manifest_is_frozen(self):
        self.assertEqual(json.loads(r2j.MANIFEST.read_text()), r2j.manifest())

    def test_expected_meanings_balanced(self):
        counts = {}
        for _, _, expected, _ in self.rows:
            counts[expected] = counts.get(expected, 0) + 1
        self.assertEqual(counts, {0: 126, 1: 126, 2: 126, 3: 126})


class Scoring(unittest.TestCase):
    def setUp(self):
        self.rows = list(r2j.suite_a()) + list(r2j.suite_b())

    def test_perfect_reader_passes(self):
        result = r2j.score(perfect(self.rows))
        self.assertTrue(result["passed"])
        self.assertEqual(result["part_a"]["perfect"], 12)
        self.assertEqual(result["part_b"]["perfect"], 24)
        self.assertEqual(result["part_b"]["stable"], 24)

    def test_missing_calls_raise(self):
        with self.assertRaises(ValueError):
            r2j.score(perfect(self.rows)[:-1])

    def test_invalid_shapes_count_wrong(self):
        good = perfect(self.rows)
        for bad in (None, {"error": "Timeout"}, reply("A", "both", finish="length"),
                    {"finish": "stop", "content": "not json", "refusal": None},
                    {"finish": "stop", "content": '{"letter": "A"}', "refusal": None},
                    {"finish": "stop", "content": '{"letter": "A", "text": "both", "x": 1}', "refusal": None},
                    {"finish": "stop", "content": '{"letter": "Z", "text": "both"}', "refusal": None},
                    {"finish": "stop", "content": '{"letter": "A", "text": "all"}', "refusal": None},
                    {**good[0], "refusal": "no"}):
            answers = [bad] + good[1:]
            result = r2j.score(answers)
            self.assertFalse(result["passed"])
            self.assertEqual(result["part_a"]["invalid"], 1)
            self.assertFalse(result["G1"])

    def test_letter_text_mismatch_is_inconsistent(self):
        good = perfect(self.rows)
        _, mapping, _, _ = self.rows[0]
        letter, wrong = next((l, MEANINGS[m]) for l, m in mapping if MEANINGS[m] != json.loads(good[0]["content"])["text"])
        result = r2j.score([reply(letter, "both" if wrong != "both" else "neither")] + good[1:])
        self.assertEqual(result["part_a"]["inconsistent"] + result["part_a"]["invalid"], 1)
        self.assertFalse(result["passed"])

    def test_constant_letter_reader_fails(self):
        result = r2j.score([reply("C", next(MEANINGS[m] for l, m in r[1] if l == "C")) for r in self.rows])
        self.assertTrue(result["G1"])
        self.assertFalse(result["G2"] or result["G3"])
        self.assertEqual(result["part_a"]["letters"], {"C": 168})

    def test_always_both_reader_fails(self):
        answers = [reply(next(l for l, m in r[1] if m == 2), "both") for r in self.rows]
        result = r2j.score(answers)
        self.assertEqual(result["part_a"]["correct"], 42)
        self.assertFalse(result["passed"])
        self.assertEqual(result["part_a"]["stable"], 12)


if __name__ == "__main__":
    unittest.main()
