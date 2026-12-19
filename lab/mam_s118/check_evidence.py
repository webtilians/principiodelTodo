import unittest
from scripts.evidence import write_names, verify_names, verify
from scripts import mam_s118 as trial
from tests.test_mam_s116 import answer


def state(names,text):
    return dict(history=["intro",text],events=[dict(id=str(i),venue=n,day="Monday",time=f"0{i}:00")
                                             for i,n in enumerate(names)],current=None,proof=None)


class Evidence(unittest.TestCase):
    def test_overlap(self):
        for fn in (write_names,verify_names):
            s = state(["Vale","Vale East","East"],"Vale East, Vale East. Vale.")
            self.assertEqual([(p["event"],p["start"]) for p in fn(s)],[("1",0),("1",11),("0",22)])
            self.assertEqual(fn(state(["Vale","Vale"],"Vale")),[])
            self.assertEqual(fn(state(["Oak Park","Park Hill"],"Oak Park Hill")),[])

    def test_boundaries(self):
        for fn in (write_names,verify_names):
            s = state(["Árbol","Árbol Alto"],"🌳 Árbol Alto, Árboles, _Árbol.")
            self.assertEqual([(x["quote"],x["start"]) for x in fn(s)],[("Árbol Alto",2)])

    def test_mutations(self):
        s = state(["Old","Old Mill"],"Parking at Old Mill.")
        p, = write_names(s)
        self.assertIn(p,verify(s))
        for changes in (dict(turn=0),dict(event="0"),dict(start=0),dict(end=14),dict(quote="Old"),
                        dict(event="0",quote="Old",end=14)):
            self.assertNotIn(dict(p,**changes),verify(s))

    def test_panel(self):
        ds = list(trial.overlap.cases())
        def ask(prompts,cap):
            if cap==768:
                return [answer(events=[dict(zip(trial.s.old.ref.FIELDS,e)) for e in d[1]],
                               detail=d[2],preference=d[3]) for d in ds]
            return [answer(signal="unclear") for p in prompts]
        for common in (False,True):
            results = trial.evaluate("overlap",ask,common)
            for x in results.values():
                self.assertEqual(len(x["data"]["checks"]),84)
