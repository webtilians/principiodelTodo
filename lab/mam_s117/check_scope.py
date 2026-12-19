import unittest
from scripts.mam_s117_policy import Scoped, scope


def sample(text,detail="insurance"):
    return dict(detail="One trip includes "+detail,events=[
        dict(id="x",venue="Elm",day="Friday",time="15:40"),
        dict(id="y",venue="Pine",day="Monday",time="10:40")],
        history=["Intro",text],proof=None,current=None)


class Isolation(unittest.TestCase):
    def test_scoped(self):
        for text in ("Insurance at Pine. Lunch still disputed.",
                     "Maybe lunch at Elm. Insurance at Pine.",
                     "Insurance at Pine. Maybe lunch at Pine."):
            state = sample(text)
            router = Scoped()
            plan = router.plan(state)
            self.assertEqual(plan[0],"scoped")
            proof = router.decide(state,plan,None)
            self.assertEqual(proof["event"],"y")
            self.assertEqual(proof["start"],text.index("Pine"))
            self.assertEqual(state["events"][0]["id"],"x")

    def test_ambiguity(self):
        for text in ("Maybe insurance at Elm. Lunch in dispute.",
                     "Insurance at Elm or Pine. Lunch disputed.",
                     "Insurance at Elm. Insurance at Pine. Maybe lunch.",
                     "Lunch disputed and insurance at Elm.",
                     "Insurance at Elm. Lunch disputed. Not sure about either."):
            self.assertIsNone(scope(sample(text)),text)

    def test_foreign(self):
        state = sample("Comemos en Pine. Hay versiones contradictorias.")
        state.update(current="x",proof={"event":"x"},pending=[{"event":"y"}])
        router = Scoped()
        self.assertIs(router.decide(state,router.plan(state),None),state["proof"])
        self.assertEqual(state["pending"],[{"event":"y"}])

    def test_pending(self):
        state = sample("Insurance at Elm. Maybe lunch.")
        state["pending"]=[{"event":"y"}]
        self.assertIsNone(scope(state))
        state["history"][-1]="Signed order confirms insurance at Elm. Lunch disputed."
        router = Scoped()
        self.assertEqual(router.decide(state,router.plan(state),None)["event"],"x")
        self.assertEqual(state["pending"],[])
