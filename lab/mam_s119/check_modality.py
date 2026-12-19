import unittest
from scripts import mam_s119 as trial
from scripts.modality import classify, Modal
from tests.test_mam_s116 import answer


class Modality(unittest.TestCase):
    def test_labels(self):
        for msg,act in [("Perhaps we could go.","H"),("Voy a solicitarlo.","I"),
                        ("The accounts conflict.","X"),("Cambio oficial.","R"),
                        ("Not confirmed.","?"),("If confirmed, call.","?"),
                        ("They disagree but the final note arrived.","?")]:
            self.assertEqual(classify(msg),act)

    def test_pending(self):
        state = dict(detail="One stay includes parking",events=[
            dict(id="x",venue="Oak",day="Friday",time="15:40"),
            dict(id="y",venue="Pine",day="Monday",time="10:40")],
            history=["Intro","Parking at Oak."],
            proof=dict(event="x",turn=1,start=11,end=14,quote="Oak"),current="x")
        policy = Modal()
        def step(msg):
            state["history"].append(msg)
            plan = policy.plan(state)
            self.assertIsNone(plan[1])
            state["proof"] = policy.decide(state,plan,None)
            state["current"] = state["proof"]["event"] if state["proof"] else None
        original = state["proof"]
        step("Maybe parking at Pine.")
        self.assertEqual(state["proof"],original)
        step("The permit says parking at Pine. Sources disagree.")
        self.assertIsNone(state["proof"])
        before = state["pending"].copy()
        self.assertEqual(len(before),2)
        step("I plan to ask for parking at Pine.")
        self.assertEqual(state["pending"],before)
        self.assertIsNone(state["proof"])
        step("Parking confirmed at Pine.")
        self.assertEqual(state["current"],"y")
        self.assertEqual(state["pending"],[])

    def test_panel(self):
        ds = list(trial.acts.cases())
        self.assertEqual(len(ds),16)
        for (_,_,_,_,_,_,rows),d in zip(trial.acts.ROWS,ds,strict=True):
            self.assertEqual(len(d[0]),7)
            self.assertCountEqual([row[0] for row in rows],"BAHIXR")
        def ask(prompts,cap):
            if cap==768:
                return [answer(events=[dict(zip(trial.s.old.ref.FIELDS,e)) for e in d[1]],
                               detail=d[2],preference=d[3]) for d in ds]
            return [answer(signal="unclear") for p in prompts]
        results = trial.evaluate("acts",ask)
        for x in results.values():
            self.assertEqual(len(x["data"]["checks"]),112)
            self.assertEqual(x["data"]["counts"]["extracted"],16)
