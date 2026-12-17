import json
import unittest

from scripts import mam_s16_run as s


def reply(**kwargs):
    return dict(text=json.dumps(kwargs), finish="stop")


def extract(d):
    return reply(events=[dict(zip(s.ref.FIELDS, event)) for event in d[1]],
                 detail=d[2], preference=d[3])


class Provenance(unittest.TestCase):
    def test_literal_only_and_turn_binding(self):
        for i, step in s.MISSES:
            d = list(s.ref.cases())[i]
            state = s.ref.extract(d[0][0], extract(d))
            state["history"] = d[0][:step+1]
            handle, evidence = next(iter(s.choices(state).items()))
            key = evidence["event"]
            checked = s.resolve(state, reply(id=key, cite=handle))
            self.assertEqual(checked[1], key)
            self.assertEqual(evidence["quote"], d[4][step][2])
            self.assertEqual(evidence["turn"], step)
            self.assertIsNone(s.resolve(state, reply(id="wrong", cite=handle))[1])
            state["history"].append(state["history"][-1])
            self.assertIsNone(s.resolve(state, reply(id=key, cite=handle))[1])

    def test_repeated_negated_and_substrings(self):
        d = next(s.probes())
        state = s.ref.extract(d[0][0], extract(d))
        for text in (d[0][1], "the 10:25 slot", "116:40", "Not 16:40.", "Tuesday"):
            state["history"] = [d[0][0], text]
            self.assertFalse(s.choices(state))
        for bad in (dict(id=None, cite="bad"), dict(id=None), dict(id=[], cite="bad")):
            with self.assertRaises(ValueError):
                s.resolve(state, reply(**bad))

    def test_all_session_contracts_with_oracle(self):
        for data in (list(s.ref.cases()), list(s.probes())):
            def ask(prompts, cap):
                if cap == 768:
                    return [extract(d) for d in data]
                out = []
                for p, d in zip(prompts, data, strict=True):
                    obj = json.loads(p[len(s.PROMPT):])
                    step = len(obj["prior"])
                    self.assertEqual(obj["prior"], d[0][:step])
                    self.assertEqual(obj["latest"], d[0][step])
                    target = d[4][step]
                    if not target:
                        out.append(reply(id=None, cite=None))
                        continue
                    key = s.ref.digest(dict(zip(s.ref.FIELDS, target)))[:16]
                    cite = next(k for k, v in obj["choices"].items() if v["event"] == key)
                    out.append(reply(id=key, cite=cite))
                return out
            counts, failures, passed, _ = s.sessions(data, ask)
            self.assertTrue(passed, failures)
            self.assertEqual(counts["perfect"], len(data))
            self.assertEqual(counts["pending"], len(data)*3)
            self.assertEqual(counts["resolved"], len(data)*2)
