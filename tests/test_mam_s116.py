import unittest
import json
from scripts import mam_s116 as s
from scripts.mam_s116_policy import Router
from scripts.mam_s116_audit import audit


def answer(**kwargs):
    return dict(text=json.dumps(kwargs),finish="stop",tokens=1)


class Timing(unittest.TestCase):
    def setUp(self):
        self.state = dict(detail="One shoot covers travel",events=[
            dict(id="x",venue="Elm",day="Friday",time="15:40"),
            dict(id="y",venue="Pine",day="Monday",time="10:40")],
            history=["Intro","Friday for styling, 10:40 for travel expenses."],
            proof=None,current=None)

    def test_travel(self):
        for arm in "ABCD":
            state = json.loads(json.dumps(self.state))
            policy = Router(arm)
            plan = policy.plan(state)
            if arm in "CD":
                self.assertEqual(plan[0],"direct")
                self.assertEqual(policy.decide(state,plan,None)["event"],"y")
            else:
                options = json.loads(plan[1].removeprefix(s.reader.v.prior.RULE))["options"]
                self.assertEqual(len(options),1 if arm=="A" else 2)
                if arm=="B":
                    self.assertEqual(plan[1],s.reader.options(state))
                    self.assertIsNone(policy.decide(state,plan,answer(signal="target:1")))
                    self.assertEqual(policy.decide(state,plan,answer(signal="target:2"))["event"],"y")

    def test_negatives(self):
        for msg in ("Travel at Pine and Elm.","Maybe travel at Pine.","No travel at Pine.",
                    "Travel at Pine?","Styling at Pine.","My sister lives at Pine.",
                    "Travel at Pine. Travel at Elm.","If travel at Pine.","Travel at Pine or Elm."):
            self.state["history"][-1] = msg
            for arm in "CD":
                self.assertNotEqual(Router(arm).plan(self.state)[0],"direct",msg)
        self.state["history"][-1] = "Travel at Pine."
        for state in (dict(self.state,current="x"),dict(self.state,pending=[{"event":"x"}])):
            self.assertNotEqual(Router("C").plan(state)[0],"direct")

    def test_invalid_is_invalid(self):
        for arm in "ABCD":
            self.state["history"][-1] = "Pine is nearby."
            r = Router(arm)
            with self.assertRaises(ValueError):
                r.decide(self.state,r.plan(self.state),answer(signal="target:9"))

    def test_multi(self):
        data = list(s.cases())
        self.assertEqual(len(data),24)
        for a,b in zip(data[::2],data[1::2]):
            self.assertEqual(a[0][1:],b[0][1:])
            self.assertNotEqual(a[2],b[2])
            self.assertEqual(len(a[0]),7)
        def model(prompts,cap):
            if cap==768:
                self.assertEqual(prompts,[s.reader.v.prior.EXTRACT+d[0][0] for d in data])
                return [answer(events=[dict(zip(s.old.ref.FIELDS,e)) for e in d[1]],
                               detail=d[2],preference=d[3]) for d in data]
            return [answer(signal="unclear") for p in prompts]
        runs = [json.loads(json.dumps(s.evaluate("multi",model))) for _ in range(3)]
        metrics = s.compare("multi",runs)
        for arm,m in metrics.items():
            self.assertEqual(m["passes"][0]["size"],168)
            if arm in "CD":
                self.assertGreater(m["passes"][0]["direct"],0)
