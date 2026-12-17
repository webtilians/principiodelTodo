import json
import unittest
from collections import Counter
from scripts import mam_s110 as s


class FrozenDialogues(unittest.TestCase):
    def test_design(self):
        items = list(s.fixtures())
        self.assertEqual(Counter(x[0] for x in items), {"es":6,"en":6})
        self.assertEqual(len({m for _,_,d in items for m in d[0]}),108)
        for lang, phases, (messages,events,detail,habit,targets) in items:
            self.assertCountEqual(phases,"start ambiguous assign aside dispute chain resolve cancel replace".split())
            self.assertEqual(len(set(events)),3)
            self.assertIn(detail,messages[0])
            self.assertIn(habit,messages[0])
            self.assertNotRegex(messages[phases.index("ambiguous")],r"[.,;:!?]")
            j = phases.index("cancel")
            self.assertIsNotNone(targets[j-1])
            self.assertIsNone(targets[j])
            self.assertNotEqual(targets[j-1], targets[-1])
            self.assertEqual(targets[phases.index("aside")],targets[phases.index("aside")-1])

    def test_prompt_isolation(self):
        items = list(s.fixtures())
        seen = set()
        def oracle(prompts, cap):
            if cap == 768:
                self.assertEqual(prompts,[s.v.prior.EXTRACT+d[0][0] for _,_,d in items])
                return [dict(finish="stop",text=json.dumps(dict(
                    events=[dict(zip(s.ref.FIELDS,e)) for e in d[1]],
                    detail=d[2],preference=d[3]))) for _,_,d in items]
            outputs = []
            for p in prompts:
                o = json.loads(p.removeprefix(s.v.prior.RULE))
                self.assertEqual(set(o),{"prior","latest","previous","detail","options"})
                j = len(o["prior"])
                i, = [i for i,(_,_,d) in enumerate(items) if d[0][:j+1]==o["prior"]+[o["latest"]]]
                seen.add(i)
                outputs.append(dict(finish="stop",text='{"signal":"unclear"}'))
            return outputs
        data = s.v.paired([d for _,_,d in items],None,oracle)["live"]
        self.assertEqual(len(data["checks"]),108)
        self.assertEqual(len(seen),12)
        self.assertFalse(data["passed"])
