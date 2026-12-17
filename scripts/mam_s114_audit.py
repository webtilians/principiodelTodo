"""Offline selection only. No model access."""
import json
from hashlib import sha256
from pathlib import Path
from scripts import mam_s114 as s


def verify(panel,arms,digest,first=None):
    def read(prefix,h):
        blob = Path(prefix+"-"+panel,"s114.json").read_bytes()
        assert sha256(blob).hexdigest()==h
        return json.loads(blob)
    logs,runs,metrics = read("result",digest)
    initial = read("trial",first) if first else None
    for r in range(3):
        prefix = initial[0][r] if initial else []
        iterator = iter(prefix+logs[r])
        def model(prompts,cap):
            h,answers = next(iterator)
            assert h==s.old.ref.digest([prompts,cap])
            return answers
        data = s.evaluate(panel,arms,model)
        assert json.loads(json.dumps(data))==runs[r] and next(iterator,None) is None
        if initial:
            assert all(runs[r][a]==initial[1][r][a] for a in s.ARMS)
        assert sum(len(b) for _,b in logs[r])<=1222*(1 if initial else 4)
    assert metrics==json.loads(json.dumps(s.compare(panel,runs,arms)))
    return metrics


def audit(hashes,union="",first=None):
    arms = (*s.ARMS,union) if union else s.ARMS
    assert set(hashes)==set(s.HASHES)
    data = {p:verify(p,arms,h,first[p] if first else None) for p,h in hashes.items()}
    winners = ""
    for arm in arms:
        def variable(a):
            return sum(m[a]["unstable"] for m in data.values())
        eligible = variable(arm)<=variable("control")
        for r in range(3):
            def rows(a):
                return [m[a]["passes"][r] for m in data.values()]
            def safety(a):
                return list(map(sum,zip(*(k["safety"] for k in rows(a)))))
            results = rows(arm)
            def count(key):
                return sum(len(k[key]) for k in results)
            total = sum(k["score"] for k in results)
            new = sum(data[p][arm]["passes"][r]["score"] for p in ("dual","single"))
            clean = all(a<=b for a,b in zip(safety(arm),safety("control")))
            eligible &= clean and count("gain")>0 and not count("loss") and not count("unsafe")
            if arm==union:
                for m in data.values():
                    kept = m[arm]["passes"][r]["gain"]
                    eligible &= all(k in kept for a in union for k in m[a]["passes"][r]["gain"])
            print("S114 totals",arm,r,total-new,new,total,count("gain"),count("loss"),
                  count("vs13"),count("reg13"),safety(arm))
        if eligible and arm in "ABC":
            winners += arm
        print("S114 gate",arm,variable(arm),eligible)
    print("S114 selected",winners)
    if union:
        assert winners==union
