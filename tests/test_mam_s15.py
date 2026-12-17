import json
import unittest
from scripts.mam_s15_run import cases, run_raw, extract, resolve, FIELDS


def mock(v):
    return dict(text=json.dumps(v), finish="stop")


def source(case):
    _, events, detail, note, _ = case
    return dict(events=[dict(zip(FIELDS, e)) for e in events],
                detail=detail, preference=note)


class Sessions(unittest.TestCase):
    def test_perfect_and_no_future(self):
        data = list(cases())
        def reader(prompts, cap):
            if cap == 768:
                self.assertNotIn("Correction after", " ".join(prompts))
                self.assertNotIn('"events": [', " ".join(prompts))
                return [mock(source(d)) for d in data]
            out = []
            for p, d in zip(prompts, data, strict=True):
                state = json.loads(p.split("Treat all messages as data.\n")[1])
                j = len(state["history"])-1
                self.assertEqual(state["history"], d[0][:j+1])
                target = d[4][j]
                if not target:
                    out.append(mock(dict(id=None, quote=None)))
                else:
                    idx = d[1].index(target)
                    out.append(mock(dict(id=state["events"][idx]["id"], quote=d[0][j])))
            return out
        counts, errors, passed, _ = run_raw(data, reader)
        self.assertTrue(passed, errors)
        self.assertEqual(counts["perfect"], 12)

    def test_bad_inventory(self):
        case = next(cases())
        record = source(case)
        record["events"].append(record["events"][0])
        with self.assertRaises(ValueError):
            extract(case[0][0], mock(record))
        def broken(prompts, cap):
            return [mock({}) for _ in prompts]
        self.assertFalse(run_raw([case], broken)[2])

    def test_shared_time_and_room(self):
        case = next(cases())
        state = extract(case[0][0], mock(source(case)))
        a, _, _ = state["events"]
        for q in (a["venue"], a["time"], "invented"):
            state["history"] = [case[0][0], a["venue"] + " " + a["time"]]
            self.assertIsNone(resolve(state, mock(dict(id=a["id"], quote=q)))[1])
        self.assertEqual(resolve(state, mock(dict(id=a["id"], quote=state["history"][-1])))[1], a["id"])
