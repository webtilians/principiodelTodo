from collections import Counter
import json
import unittest
from scripts import mam_s113 as s


class Stability(unittest.TestCase):
    def test_inventory(self):
        rows = list(s.fixtures())
        self.assertEqual(len(set(x[2] for x in rows)),12)
        for lang in ("es","en"):
            single = [x for x in rows if x[:2]==("single",lang)]
            dual = [x for x in rows if x[:2]==("dual",lang)]
            self.assertEqual(sorted(len(x[-1][0]) for x in single),[6,7,8,9])
            self.assertEqual(Counter(x[2] for x in dual),Counter({dual[0][2]:2,dual[2][2]:2}))
            for a,b in zip(dual[::2],dual[1::2]):
                self.assertEqual(a[-1][0][1:],b[-1][0][1:])
                self.assertNotEqual(a[-1][2],b[-1][2])
                self.assertEqual(len(a[-1][0]),9)
        for _,_,_,_,tags,(msgs,events,detail,habit,gold) in rows:
            self.assertEqual(len(msgs),len(gold))
            self.assertIn(detail,msgs[0])
            self.assertIn(habit,msgs[0])
            for event in events:
                for word in event:
                    self.assertIn(word,msgs[0])
            for j,tag in enumerate(tags):
                if tag=="aside":
                    self.assertEqual(gold[j],gold[j-1])

    def test_stable_error_and_variation(self):
        def run(answer,proof,ok):
            return dict(checks=[[0,0,ok]],initial=[dict(text="seed")],
                        failures=[] if ok else [[0,0,"miss"]],
                        records={"0":[[dict(text=answer),proof]]})
        a,b = run("a",None,False),run("b",None,False)
        c = run("c",dict(event="a"),True)
        x = s.stability("raw",[a,b,a])
        self.assertEqual((x["wrong"],x["decision"],x["raw"]),(1,0,1))
        x = s.stability("raw",[a,b,c])
        self.assertEqual((x["mixed"],x["decision"]),(1,1))

    def test_fresh_threads_and_missing_literal(self):
        cases = {d[0][0]:d for *_,d in s.fixtures()}
        self.assertEqual(len(cases),16)
        def model(prompts,cap):
            answers = []
            for p in prompts:
                if cap==768:
                    d = cases[p.removeprefix(s.parent.v.prior.EXTRACT)]
                    obj = dict(events=[dict(zip(s.ref.FIELDS,e)) for e in d[1]],
                               detail=d[2],preference=d[3])
                else:
                    obj = dict(signal="unclear")
                    msg = json.loads(p.removeprefix(s.parent.v.prior.RULE))
                    d = cases[msg["prior"][0] if msg["prior"] else msg["latest"]]
                    self.assertEqual(msg["prior"]+[msg["latest"]],d[0][:len(msg["prior"])+1])
                answers.append(dict(text=json.dumps(obj),finish="stop"))
            return answers
        for panel,count in [("single",60),("dual",72)]:
            data,passed = s.evaluate(panel,model)
            self.assertFalse(passed)
            obs = list(s.observations(panel,json.loads(json.dumps(data))))
            self.assertEqual(len(set(x[0] for x in obs)),count)
            if panel=="single":
                self.assertTrue(any(x[5]=="pronoun" and x[2]=="<bypass>" and not x[1] for x in obs))
