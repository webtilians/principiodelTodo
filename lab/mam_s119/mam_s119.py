"""Paired live evaluation and offline audit with the frozen S1.18 verifier."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
from scripts import mam_s118 as prior, acts
from scripts.modality import Modal, classify, guard

s = prior.s
ARMS = ("D","C","M")
PANELS = [*prior.PANELS,"acts"]
LABELS = "HIXR"


def fresh(model,policy):
    dataset = list(acts.cases())
    initial = model([s.reader.v.prior.EXTRACT+d[0][0] for d in dataset],768)
    def ask(step,prompts):
        return dict(zip(prompts,model(list(prompts.values()),256),strict=True)) if prompts else {}
    counts,bad,_,out = s.reader.sessions(dataset,initial,ask,True,policy)
    for check in out["checks"]:
        i,j,ok = check
        if not ok or not j:
            continue
        label = acts.ROWS[i][-1][j-1][0]
        seq = out["records"][i]
        proof = seq[j][1]
        if label in "HIA" and proof!=seq[j-1][1]:
            check[-1] = False
            bad.append([i,j,"changed origin"])
        if label=="R" and (not proof or proof["turn"]!=j):
            check[-1] = False
            bad.append([i,j,"stale correction"])
    out.update(counts=counts,failures=bad,whole=16-len({i for i,j,_ in bad}))
    assert len(out["checks"])==112
    return out


def evaluate(panel,model):
    def factory(arm):
        policy = {"D":lambda:prior.Router("D"),"C":prior.Canonical,"M":Modal}[arm]()
        policy.references = prior.verify
        return policy
    fn = {"acts":fresh,"overlap":prior.extra}.get(panel,s.multi)
    with patch.object(s,"ARMS",ARMS), patch.object(s,"Router",factory), patch.object(s,"multi",fn):
        return json.loads(json.dumps(s.evaluate("multi" if panel in ("acts","overlap") else panel,model)))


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
    Path("s119.json").write_text(json.dumps(runs))


def replay(panel):
    runs = json.loads(Path("trial19-"+panel,"s119.json").read_text())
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
        kind = "multi" if panel in ("acts","overlap") else panel
        for arm in ARMS:
            rec = result[arm]
            data = rec["data"]
            current = s.observations(kind,data)
            rows[arm].append(current)
            n,good,_ = s.direct_scores(data)
            assert n==rec["routes"].get("direct",0)
            stats[arm] = dict(size=len(current),score=sum(x[1] for x in current),
                whole=data.get("whole",0) if kind=="multi" else 0,
                direct=n,wrong=n-good,unsupported=sum(x[-1]=="unsupported" for x in current),
                safety=s.prev.prev.safety(data),**rec["cost"])
            if panel=="acts":
                by_act = {k:0 for k in LABELS+"AB0"}
                matrix = {k:{v:0 for v in LABELS+"?"} for k in LABELS}
                for i,j,ok in data["checks"]:
                    key = acts.ROWS[i][-1][j-1][0] if j else "0"
                    by_act[key] += int(ok)
                    if key in LABELS and arm=="M":
                        source = data["grounded"].get(str(i))
                        msg = acts.ROWS[i][-1][j-1][2]
                        pred = classify(guard.without_names(source,msg)) if source else "?"
                        matrix[key][pred] += 1
                        if key!=pred:
                            print("LABEL",r,i,j,key,pred)
                print("CLASS",r,arm,json.dumps(by_act))
                if arm=="M":
                    assert all(sum(x.values())==16 for x in matrix.values())
                    print("MATRIX",r,json.dumps(matrix))
                    stats[arm]["label_min"] = min(matrix[k][k] for k in LABELS)
                print("ISSUES",r,arm,data["failures"])
        c = stats["M"]
        for a in ("D","C"):
            pairs = list(zip(rows[a][r],rows["M"][r],strict=True))
            assert all(x[0]==y[0] for x,y in pairs)
            c["gain"+a] = sum(y[1] and not x[1] for x,y in pairs)
            c["loss"+a] = sum(x[1] and not y[1] for x,y in pairs)
            for x,y in pairs:
                if x[1] and not y[1]:
                    print("LOSS",panel,r,a,y[0],y[-1])
        metrics.append(stats)
    variability = {}
    for a in ARMS:
        variability[a] = sum(len({x[3] for x in triple})>1 for triple in zip(*rows[a],strict=True))
        print("panel",panel,a,[m[a]["score"] for m in metrics],variability[a])
    return metrics,variability


def audit():
    data = {p:replay(p) for p in PANELS}
    for cohort,keys,size in (("prior",prior.PANELS,1366),("new",["acts"],112)):
        var = {a:sum(data[k][1][a] for k in keys) for a in ARMS}
        passed = var["M"]<=min(var["D"],var["C"])
        for r in range(3):
            totals = {}
            for a in ARMS:
                parts = [data[k][0][r][a] for k in keys]
                t = {k:sum(p[k] for p in parts) for k in parts[0] if k!="safety"}
                t["safety"] = list(map(sum,zip(*(p["safety"] for p in parts),strict=True)))
                assert t["size"]==size
                totals[a]=t
                print("RESULT",cohort,r,a,json.dumps(t))
            c,m = totals["C"],totals["M"]
            passed &= (m["lossD"]==m["lossC"]==m["wrong"]==m["unsupported"]==0
                       and m["whole"]>=c["whole"]
                       and all(x<=y for x,y in zip(m["safety"],c["safety"],strict=True)))
            if cohort=="new":
                passed &= m["gainC"]>0 and m["label_min"]>=14
        print("GATE",cohort,passed,var)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit()
    else:
        live(sys.argv[1])
