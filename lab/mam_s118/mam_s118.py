"""Frozen paired experiment. The same decisions receive both evidence checks."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
from scripts import mam_s116 as s, overlap
from scripts.mam_s117_policy import Scoped, Router
from scripts.evidence import Canonical, verify

ARMS = ("D","S","C")
PANELS = [*s.PANELS,"overlap"]


def extra(model,policy):
    dataset = list(overlap.cases())
    initial = model([s.reader.v.prior.EXTRACT+d[0][0] for d in dataset],768)
    def ask(step,prompts):
        return dict(zip(prompts,model(list(prompts.values()),256),strict=True)) if prompts else {}
    counts,bad,passed,out = s.reader.sessions(dataset,initial,ask,True,policy)
    for check in out["checks"]:
        i,j,ok = check
        if ok and j and overlap.ROWS[i//2][-1][j-1][1]=="aside":
            records = out["records"][i]
            if records[j][1]!=records[j-1][1]:
                bad.append([i,j,"changed origin"])
                check[-1] = False
    out.update(counts=counts,failures=bad,whole=6-len({i//2 for i,j,_ in bad}))
    assert len(out["checks"])==84
    return out


def evaluate(panel,model,common=False):
    def factory(arm):
        policy = {"D":lambda:Router("D"),"S":Scoped,"C":Canonical}[arm]()
        if common:
            policy.references = verify
        return policy
    with patch.object(s,"ARMS",ARMS), patch.object(s,"Router",factory), patch.object(
            s,"multi",extra if panel=="overlap" else s.multi):
        return json.loads(json.dumps(s.evaluate("multi" if panel=="overlap" else panel,model)))


def live(panel):
    assert panel in PANELS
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
    Path("s118.json").write_text(json.dumps(runs))


def replay(panel):
    runs = json.loads(Path("trial18-"+panel,"s118.json").read_text())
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
        it = iter(log)
        common = evaluate(panel,ask,True)
        assert next(it,None) is None
        stats = {}
        kind = "multi" if panel=="overlap" else panel
        legacy = {}
        for arm in ARMS:
            rec = common[arm]
            data = rec["data"]
            raw = result[arm]["data"]
            assert rec["cost"]==result[arm]["cost"] and rec["routes"]==result[arm]["routes"]
            def traces(x):
                return [(g.get("records"),g.get("journal")) for g in x.get("groups",{"root":x}).values()]
            assert traces(data)==traces(raw)
            legacy[arm] = s.observations(kind,raw)
            current = s.observations(kind,data)
            rows[arm].append(current)
            n,good,_ = s.direct_scores(data)
            assert n==rec["routes"].get("direct",0)
            stats[arm] = dict(size=len(current),score=sum(x[1] for x in current),
                legacy=sum(x[1] for x in legacy[arm]),whole=data.get("whole",0) if kind=="multi" else 0,
                direct=n,wrong=n-good,unsupported=sum(x[-1]=="unsupported" for x in current),
                safety=s.prev.prev.safety(data),**rec["cost"])
            for x,y in zip(legacy[arm],current,strict=True):
                assert x[0]==y[0] and x[3]==y[3]
        c = stats["C"]
        for a in ("D","S"):
            pairs = list(zip(rows[a][r],rows["C"][r],strict=True))
            assert all(x[0]==y[0] for x,y in pairs)
            c["gain"+a] = sum(y[1] and not x[1] for x,y in pairs)
            c["loss"+a] = sum(x[1] and not y[1] for x,y in pairs)
            c["changed"+a] = sum(x[3]!=y[3] for x,y in pairs)
            for x,y in pairs:
                if x[1] and not y[1]:
                    print("LOSS",panel,r,a,y[0],y[-1])
        c["lostLegacyD"] = sum(x[1] and not y[1] for x,y in zip(legacy["D"],rows["C"][r],strict=True))
        if kind=="multi":
            for a in ARMS:
                print("MIX",panel,r,a,common[a]["data"]["failures"])
        metrics.append(stats)
    variability = {}
    for a in ARMS:
        variability[a] = sum(len({x[3] for x in triple})>1 for triple in zip(*rows[a],strict=True))
        print("panel",panel,a,[m[a]["score"] for m in metrics],variability[a])
    return metrics,variability


def audit():
    data = {p:replay(p) for p in PANELS}
    for cohort,keys,size in (("prior",s.PANELS,1282),("new",["overlap"],84)):
        var = {a:sum(data[k][1][a] for k in keys) for a in ARMS}
        passed = var["C"]<=var["D"]
        for r in range(3):
            totals = {}
            for a in ARMS:
                parts = [data[k][0][r][a] for k in keys]
                t = {k:sum(p[k] for p in parts) for k in parts[0] if k!="safety"}
                t["safety"] = list(map(sum,zip(*(p["safety"] for p in parts),strict=True)))
                assert t["size"]==size
                totals[a]=t
                print("RESULT",cohort,r,a,json.dumps(t))
            d,c = totals["D"],totals["C"]
            passed &= (c["gainD"]>0 and c["lossD"]==c["lossS"]==c["lostLegacyD"]==0
                       and c["wrong"]==c["unsupported"]==0 and c["whole"]>=d["whole"]
                       and all(x<=y for x,y in zip(c["safety"],d["safety"],strict=True)))
        print("GATE",cohort,passed,var)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit()
    else:
        live(sys.argv[1])
