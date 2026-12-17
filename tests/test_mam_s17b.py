import json
import unittest
from scripts import mam_s17b as s


def reply(**kwargs):
    return dict(text=json.dumps(kwargs), finish="stop", tokens=0)


def extraction(d):
    return reply(events=[dict(zip(s.ref.FIELDS, event)) for event in d[1]],
                 detail=d[2], preference=d[3])


class Hybrid(unittest.TestCase):
    def test_candidate_coverage_and_no_future(self):
        for name, generator in s.PANEL.items():
            dataset = list(generator())
            calls = []
            def oracle(prompts, cap):
                step = len(calls) - 1
                calls.append(len(prompts))
                if cap == 768:
                    self.assertEqual(prompts, [s.EXTRACT + d[0][0] for d in dataset])
                    return [extraction(d) for d in dataset]
                outputs = []
                for p in prompts:
                    obj = json.loads(p[len(s.RULE):])
                    d, = [d for d in dataset if d[0][:step] == obj["prior"]
                          and d[0][step] == obj["latest"]]
                    target = d[4][step]
                    if not target:
                        choice = 0
                    elif obj["previous"] == dict(zip(s.ref.FIELDS, target)):
                        choice = -1
                    else:
                        choice = next(o["choice"] for o in obj["options"]
                                      if o["event"] == dict(zip(s.ref.FIELDS, target)))
                    outputs.append(reply(choice=choice))
                return outputs
            counts, failed, passed, output = s.run_sessions(dataset, oracle)
            self.assertTrue(passed, (name, failed))
            self.assertEqual(counts["perfect"], len(dataset))
            self.assertGreater(counts["skipped"], 0)
            if name == "new":
                self.assertEqual(calls[1], 6)
                for i in range(0,12,2):
                    self.assertEqual(output["records"][i][1][1]["turn"], 0)

    def test_closed_choices(self):
        d = next(s.fresh())
        state = s.ref.extract(d[0][0], extraction(d))
        state["history"] = [d[0][0]]
        for ans in [None, reply(choice=True), reply(choice=-1), reply(choice=99),
                    reply(choice=1, quote="invented"), reply(choice="1")]:
            with self.assertRaises(ValueError):
                s.apply(state, ans)

    def test_no_blind_bypass_after_resolution(self):
        d = next(s.fresh())
        state = s.ref.extract(d[0][0], extraction(d))
        state["history"] = [d[0][0]]
        proof = s.apply(state, reply(choice=1))
        state.update(current=proof["event"], proof=proof)
        state["history"].append("I withdraw that.")
        self.assertIsNotNone(s.options(state))
        self.assertIsNone(s.apply(state, reply(choice=0)))
        self.assertEqual(s.apply(state, reply(choice=-1)), proof)
