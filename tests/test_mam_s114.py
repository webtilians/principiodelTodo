import json
import unittest
from scripts import mam_s114 as s
from scripts.mam_s114_policies import Policy,base


def answer(**kwargs):
    return dict(text=json.dumps(kwargs),finish="stop")


class Trials(unittest.TestCase):
    def setUp(self):
        names = ["Park","Park West","Rock and Roll"]
        self.events = [dict(venue=x,day="Monday",time=f"1{i}:00") for i,x in enumerate(names)]
        self.intro = "One tour has tea. I play bass. " + ", ".join(
            f"{e['venue']} on Monday at {e['time']}" for e in self.events)+"."
        self.state = dict(events=[dict(e,id=str(i)) for i,e in enumerate(self.events)],
                          history=[self.intro],journal=[])

    def test_literal(self):
        for phrase,want in [("Park West",["1"]),("Rock and Roll",["2"]),
                            ("Not Park West",[]),("Park Westside",["0"]),("Monday",[])]:
            state = dict(self.state,history=[self.intro,phrase])
            refs = Policy("A").references(state)
            self.assertEqual([r["event"] for r in refs],want)
            for r in refs:
                self.assertEqual(phrase[r["start"]:r["end"]],r["quote"])

    def test_antecedent(self):
        state = self.state
        state["history"] += ["The second one I mentioned.","That's the one with tea."]
        p, = Policy("B").references(state)
        self.assertEqual(p["event"],"1")
        for proof in (p,p["antecedent"],p["cue"]):
            self.assertEqual(proof["quote"],state["history"][proof["turn"]][proof["start"]:proof["end"]])
        for cue in ("The first or second I mentioned.","The first and last I mentioned.",
                    "I mentioned a list.","Not the first mentioned."):
            state["history"][1]=cue
            self.assertFalse(Policy("B").references(state))

    def test_repair(self):
        a = answer(events=self.events,detail="",preference="I play bass")
        with self.assertRaises(ValueError):
            base.v.extract(self.intro,a)
        self.assertEqual(Policy("C").extract(self.intro,a)["detail"],"One tour has tea")
        for text in (self.intro+" One tour has lunch.",self.intro[18:],self.intro.replace("One","No")):
            with self.assertRaises(ValueError):
                Policy("C").extract(text,a)

    def test_coupling_and_fresh_pass(self):
        cases = {d[0][0]:d for *_,d in s.old.fixtures()}
        starts = []
        def model(prompts,cap):
            if cap==768:
                items = [cases[p.removeprefix(base.v.prior.EXTRACT)] for p in prompts]
                starts.extend(items)
                return [answer(events=[dict(zip(s.old.ref.FIELDS,e)) for e in d[1]],
                               detail=d[2],preference=d[3]) for d in items]
            return [answer(signal="unclear") for p in prompts]
        for n in (1,2):
            data = s.evaluate("single",s.ARMS,model)
            self.assertEqual(len(starts),n*8)
            self.assertTrue(all(len(x["checks"])==60 for x in data.values()))
