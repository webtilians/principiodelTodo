import unittest
from scripts.mam_s115_policy import factory, valid


class Guard(unittest.TestCase):
    def setUp(self):
        self.events = [dict(id=str(i),venue=n,day="Friday",time=f"1{i}:00")
                       for i,n in enumerate(("Hill","Hill Top","Sun and Moon"))]
        self.intro = "Hill on Friday at 10:00, Hill Top on Friday at 11:00, Sun and Moon on Friday at 12:00."
        self.state = dict(events=self.events,detail="One class includes parking",
                          history=[self.intro],journal=[])

    def test_partial_identity(self):
        s = dict(self.state,history=[self.intro,"Parking at Hill Top."])
        self.assertFalse(factory("V").references(s))
        self.assertEqual(factory("VA").references(s)[0]["event"],"1")
        s["history"][-1] = "Not Hill Top."
        self.assertFalse(factory("VA").references(s))

    def test_other_subject(self):
        s = dict(self.state,history=[self.intro,"Signed agreement for insurance at Hill Top."])
        self.assertTrue(factory("VA").hold(s))
        self.assertFalse(factory("VA").references(s))
        s["history"][-1] = "Insurance at Hill Top and parking at Sun and Moon."
        self.assertFalse(factory("VA").hold(s))
        self.assertEqual([x["event"] for x in factory("VA").references(s)],["2"])

    def test_chain(self):
        s = self.state
        s["history"].append("Parking at Hill Top.")
        s["journal"] = [dict(active=None),dict(active=factory("A").references(s)[0])]
        s["history"].append("That one, yes.")
        p, = factory("VAB").references(s)
        self.assertTrue(valid(s,p))
        for bad in (dict(turn=0),dict(start=0),dict(event="0"),dict(quote="Hill")):
            self.assertFalse(valid(s,dict(p,antecedent=dict(p["antecedent"],**bad))))
        s["history"].insert(-1,"I have to take a call.")
        self.assertFalse(valid(s,p))
        self.assertFalse(factory("VAB").references(s))

    def test_cannot_inherit_truncated_origin(self):
        s = self.state
        s["history"].append("Parking at Hill Top.")
        s["journal"] = [dict(active=None),dict(active=factory("B").references(s)[0])]
        s["history"].append("That one, yes.")
        self.assertTrue(factory("B").references(s))
        self.assertFalse(factory("VB").references(s))

    def test_ordinal(self):
        s = self.state
        s["history"].extend(["The second one I mentioned.","That one."])
        p, = factory("VB").references(s)
        self.assertEqual(p["event"],"1")
        self.assertFalse(valid(s,dict(p,cue=dict(p["cue"],quote="first"))))
        s["history"][-2]="First or second, I forget."
        self.assertFalse(factory("VB").references(s))
