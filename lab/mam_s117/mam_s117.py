"""Paired execution and deterministic replay of a pinned S1.16 experiment."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
from scripts import mam_s116 as s
from scripts.mam_s117_policy import Scoped, Router

ARMS = ("D","S")


def evaluate(panel,model):
    def factory(arm):
        return Scoped() if arm=="S" else Router("D")
    with patch.object(s,"ARMS",ARMS), patch.object(s,"Router",factory):
        return json.loads(json.dumps(s.evaluate(panel,model)))


def live(panel):
    assert panel in s.PANELS
    runs = []
    for r in range(3):
        log = []
        def ask(prompts,cap):
            answers = s.old.ref.model(prompts,cap)
            log.append([s.old.ref.digest([prompts,cap]),answers])
            return answers
        result = evaluate(panel,ask)
        runs.append([log,result])
        print("completed",panel,r,len(log),flush=True)
    Path("s117.json").write_text(json.dumps(runs))


def replay(panel):
    runs = json.loads(Path("trial17-"+panel,"s117.json").read_text())
    assert len(runs)==3
    rows = {a:[] for a in ARMS}
    metrics = []
    for r,(log,result) in enumerate(runs):
        it = iter(log)
        def ask(prompts,cap):
            digest,answers = next(it)
            assert digest==s.old.ref.digest([prompts,cap])
            return answers
        assert evaluate(panel,ask)==result and next(it,None) is None
        stats = {}
        for arm in ARMS:
            rec = result[arm]
            data = rec["data"]
            current = s.observations(panel,data)
            rows[arm].append(current)
            n,good,_ = s.direct_scores(data)
            assert n==rec["routes"].get("direct",0)
            stats[arm] = dict(size=len(current),score=sum(x[1] for x in current),
                whole=data.get("whole",0),direct=n,wrong=n-good,
                safety=s.prev.prev.safety(data),isolated=rec["routes"].get("isolated",0),**rec["cost"])
        for x,y in zip(rows["D"][r],rows["S"][r],strict=True):
            assert x[0]==y[0]
            if x[1]!=y[1]:
                print("delta",panel,r,y[0],"gain" if y[1] else "loss")
            for key,flag in (("loss",x[1] and not y[1]),("gain",y[1] and not x[1]),
                             ("bad",y[-1]=="unsupported" and x[-1]!="unsupported")):
                stats["S"][key] = stats["S"].get(key,0)+int(flag)
        metrics.append(stats)
    variability = {}
    for a in ARMS:
        variability[a] = sum(len({x[3] for x in triple})>1 for triple in zip(*rows[a],strict=True))
        print("panel",panel,a,[m[a]["score"] for m in metrics],variability[a])
    return metrics,variability


def audit():
    panels = {p:replay(p) for p in s.PANELS}
    var = {a:sum(v[a] for _,v in panels.values()) for a in ARMS}
    passed = var["S"]<=var["D"]
    whole = 0
    for r in range(3):
        totals = {}
        for a in ARMS:
            parts = [m[r][a] for m,_ in panels.values()]
            t = {k:sum(p[k] for p in parts) for k in parts[0] if k!="safety"}
            t["safety"] = list(map(sum,zip(*(p["safety"] for p in parts),strict=True)))
            assert t["size"]==1282
            totals[a]=t
            print("RESULT",r,a,json.dumps(t))
        d,c = totals["D"],totals["S"]
        whole += c["whole"]-d["whole"]
        passed &= (c["gain"]>0 and c["loss"]==c["bad"]==c["wrong"]==0 and c["whole"]>=d["whole"]
                   and all(x<=y for x,y in zip(c["safety"],d["safety"],strict=True)))
    print("GATE",passed and whole>0,var,whole)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit()
    else:
        live(sys.argv[1])
