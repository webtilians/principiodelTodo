import json
import unittest
from scripts import mam_s19 as s


def reply(signal):
    return dict(text=json.dumps(dict(signal=signal)), finish="stop")


class Transitions(unittest.TestCase):
    def test_all_live_inputs_without_future(self):
        for name, generator in s.PANEL.items():
            dataset = list(generator())
            calls = []
            def oracle(prompts, cap):

                calls.append(len(prompts))
                if cap == 768:
                    self.assertEqual(prompts, [s.prior.EXTRACT + d[0][0] for d in dataset])
                    return [dict(text=json.dumps(dict(
                        events=[dict(zip(s.ref.FIELDS, event)) for event in d[1]],
                        detail=d[2], preference=d[3])), finish="stop") for d in dataset]
                outputs = []
                for p in prompts:
                    obj = json.loads(p[len(s.prior.RULE):])
                    step = len(obj["prior"])
                    d, = [d for d in dataset if d[0][:step] == obj["prior"]
                          and d[0][step] == obj["latest"]]
                    target = d[4][step]
                    if step == 1 or (name in ("scope","interruption") and step in (3,4)):
                        signal = "unrelated"
                    elif not target:
                        signal = "conflict" if obj["previous"] else "unclear"
                    else:
                        choice = next(o["choice"] for o in obj["options"]
                                      if o["event"] == dict(zip(s.ref.FIELDS, target)))
                        signal = f"target:{choice}"
                    outputs.append(reply(signal))
                return outputs
            saved = oracle([s.prior.EXTRACT+d[0][0] for d in dataset],768)
            result = s.paired(dataset, saved, oracle)
            self.assertEqual(result["fixed"]["unique"], 0)
            output = result["live"]
            counts, failed, passed = (output[k] for k in ("counts","failures","passed"))
            self.assertTrue(passed, (name, failed))
            self.assertEqual(counts["perfect"], len(dataset))
            self.assertEqual(len(output["checks"]), sum(len(d[0]) for d in dataset))
            if name == "interruption":
                for seq in output["records"].values():
                    self.assertEqual([x[1]["turn"] if x[1] else None for x in seq],
                                     [None, None, 2, 2, 2, 5, None, 7])

    def test_keep_or_suspend(self):
        state = dict(detail="One visit has a fee", events=[dict(id="a", venue="Elm", day="Monday", time="09:30")], current=None, proof=None, history=["Intro", "Small talk"])
        self.assertIsNone(s.apply(state, reply("unrelated")))
        state.update(current="a", proof={"event": "a"})
        for signal in ("unclear", "unrelated"):
            self.assertEqual(s.apply(state, reply(signal)), state["proof"])
        self.assertIsNone(s.apply(state, reply("conflict")))
        self.assertIsNotNone(s.options(state))
        for bad in (None, reply(1), reply("target:1"), reply("target:-1"), reply("keep")):
            with self.assertRaises(ValueError):
                s.apply(state, bad)


    def test_bounds(self):
        full = "One session requires a badge"
        self.assertEqual(s.anchor(full + ". Another.", "requires a badge"), (0,len(full)))
        for text in (full+". "+full, "No badge", "badges", "A badge and a hat"):
            with self.assertRaises(ValueError):
                s.anchor(text,"badge")

    def test_scope_and_competing_ids(self):
        events = [dict(id=str(i), venue=v, day="Monday", time=t)
                  for i,(v,t) in enumerate([("Elm","09:30"),("Oak","17:00")])]
        def refs(msg):
            return s.references(dict(history=["intro",msg], events=events))
        for msg in ("Monday", "Elm was cancelled", "If Oak works", "Elm no está confirmado"):
            self.assertFalse(refs(msg))
        msg = "Elm was cancelled, but Oak is confirmed."
        proof, = refs(msg)
        self.assertEqual(proof["event"], "1")
        self.assertEqual(msg[proof["start"]:proof["end"]],"Oak")
