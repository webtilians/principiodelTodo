import json
import unittest
from scripts import mam_s112 as s


def response(**obj):
    return dict(text=json.dumps(obj),finish="stop")


def extract(d):
    return response(events=[dict(zip(s.ref.FIELDS,e)) for e in d[1]],
                    detail=d[2],preference=d[3])


class Conflict(unittest.TestCase):
    def test_bad_signal(self):
        d = next(s.parent.disputes())
        state = s.v.extract(d[0][0],extract(d))
        state["history"] = d[0][:2]
        with self.assertRaises(ValueError):
            s.transition(state,response(signal="target:99"))
        self.assertNotIn("journal",state)

    def test_transitions(self):
        for panel in s.PANELS[2:]:
            if panel=="dialogue":
                data = [x[2] for x in s.prev.fixtures()]
            elif panel=="dispute":
                data = list(s.parent.disputes())
            elif panel=="restored":
                data = list(s.restored())
            elif panel=="contrast":
                data = list(s.contrasts())
            else:
                data = list(s.v.PANEL[panel]())
            def oracle(prompts,cap):
                if cap==768:
                    self.assertEqual(prompts,[s.v.prior.EXTRACT+d[0][0] for d in data])
                    return [extract(d) for d in data]
                result = []
                for p in prompts:
                    obj = json.loads(p.removeprefix(s.v.prior.RULE))
                    j = len(obj["prior"])
                    d, = [d for d in data if d[0][:j+1]==obj["prior"]+[obj["latest"]]]
                    target = d[4][j]
                    if panel in ("dispute","restored") and j in (2,4):
                        # Force even an unsupported change of mind from the model.
                        target = d[1][(d[1].index(d[4][1])+1)%3]
                    if panel=="contrast" and j in (2,3,6):
                        target = d[1][(d[1].index(d[4][1])+1)%3] if j!=6 else d[4][1]
                    if not j or target != d[4][j-1]:
                        if target:
                            choice = next(x["choice"] for x in obj["options"]
                                          if x["event"]==dict(zip(s.ref.FIELDS,target)))
                            signal = f"target:{choice}"
                        else:
                            signal = "conflict" if obj["previous"] else "unclear"
                    else:
                        signal = "unrelated"
                    result.append(response(signal=signal))
                return result
            if panel in ("restored","contrast"):
                out,passed = s.evaluate(panel,oracle)
                self.assertEqual(len(out["veto"]),36 if panel=="contrast" else 4)
                self.assertTrue(passed)
            else:
                def ask(step,prompts):
                    return dict(zip(prompts,oracle(list(prompts.values()),256)))
                _,failed,passed,_ = s.sessions(data,[extract(d) for d in data],ask,panel=="dispute")
                self.assertTrue(passed,(panel,failed))

    def test_negated_venue_never_offered(self):
        for d in s.contrasts():
            state = s.v.extract(d[0][0],extract(d))
            state["history"] = d[0][:6]
            self.assertEqual([p["quote"] for p in s.references(state)],[d[4][5][0]])
