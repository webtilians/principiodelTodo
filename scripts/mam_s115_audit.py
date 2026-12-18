"""Offline selection only. No model access."""
import json
from hashlib import sha256
from pathlib import Path
from scripts import mam_s115 as s


def verify(panel,arms,digest,first=None):
    def read(prefix,h):
        blob = Path(prefix+"-"+panel,"s115.json").read_bytes()
        assert sha256(blob).hexdigest()==h
        return json.loads(blob)
    logs,runs,metrics = read("result",digest)
    initial = read("trial15",first) if first else None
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
        assert sum(len(b) for _,b in logs[r])<=1222*(1 if initial else 8)
    assert metrics==json.loads(json.dumps(s.compare(panel,runs,arms)))
    # Matched gains and losses against V and each corresponding raw arm.
    for arm in arms:
        if not arm.startswith("V") or arm=="V":
            continue
        for other in (("V",arm[1:]) if len(arm)==2 else ("V",*("V"+a for a in arm[1:]))):
            deltas = []
            for run in runs:
                rows = zip(run[other]["checks"],run[arm]["checks"],strict=True)
                wins,losses = [],[]
                for x,y in rows:
                    assert x[:-1]==y[:-1]
                    if x[-1]!=y[-1]:
                        (wins if y[-1] else losses).append(y[:-1])
                deltas.append((len(wins),len(losses)))
                if losses:
                    print("S115 lost",panel,arm,other,losses)
            metrics[arm][other] = deltas
    return metrics


def audit(hashes,union="",first=None):
    arms = (*s.ARMS,union) if union else s.ARMS
    assert set(hashes)==set(s.HASHES)
    data = {p:verify(p,arms,h,first[p] if first else None) for p,h in hashes.items()}
    def variable(a):
        return sum(m[a]["unstable"] for m in data.values())
    winners = ""
    for arm in arms:
        eligible = variable(arm)<=variable("control") and arm.startswith("V")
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
            if arm.startswith("V") and len(arm)>1:
                others = ("V",arm[1:]) if len(arm)==2 else ("V",*("V"+a for a in arm[1:]))
                for other in others:
                    wins,losses = map(sum,zip(*(m[arm][other][r] for m in data.values())))
                    print("S115 pair",arm,other,r,wins,losses)
                    if other=="V":
                        eligible &= wins>0 and not losses
                    if arm==union:
                        eligible &= not losses
            print("S115 totals",arm,r,total-new,new,total,count("gain"),count("loss"),safety(arm))
        if eligible and len(arm)==2:
            winners += arm[1]
        print("S115 gate",arm,variable(arm),eligible)
    print("S115 selected",winners)
    if union:
        assert "V"+winners==union
