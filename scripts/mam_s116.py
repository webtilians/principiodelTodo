"""Order-of-intervention experiment and paired scoring."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
from scripts import mam_s115 as prev, mam_s115_audit as baseline
from scripts.mam_s116_cases import ROWS, cases
from scripts.mam_s116_policy import Router, BLOCK, RELATION

old = prev.old
reader = old.parent
HASHES = {
    "raw": "8ad84f836df6425a9f03e096cc5374becc3cb2b80d39ac07d255222b0c536da1",
    "dispute": "0f7134a2e76dece339aa9f6fd4884ddc127ca352f199ac11c82a191b953f2ea0",
    "fresh": "416528e0d78d49cd18129086ffa8e3348a00a276fc479e9384f2e2ee0e6e2a57",
    "scope": "facb649e08f4b0ee85967c1d13c0af53af0270a7828ecc91c31e4ed18556ebc7",
    "dialogue": "fc8ad7a30024f32950d3734749a1579bb6dc13b1c5c1878c0d95d1571bd6ae2a",
    "probe": "c65c1438689cf3930c239379ad455218763bed3327dc0980fc911c9b0c41e057",
    "dual": "673c1eb5ed7a307cf620b7e0da710f851c3b444d0b1a3b6b188812efacf50c4f",
    "restored": "0fc23783d33a18f526a8691fb180e1e984185d50b3c6ab8087c3ba398d72c435",
    "interruption": "e7bc7d8c112da13eef4dbd751d475b47770dfc861cb635f7c18d728c81ef08da",
    "old": "df4331c69d90f18eb44c9c69e3dd82228e1682adb91083f6b47ae2e226ae7e1e",
    "contrast": "ef6bcfaa98e88107745b154d654d4c05fd4644b165eb1d4e5f1c0c2a1471b077",
    "new": "191531c51d1eb36ecd9df7d2e822086f2920bdb9dc070df758de630d329885d6",
    "single": "16a8a5a9088ed4d6935ec2a5f7b8e07a2e9d837e86ef97cc34c8b8d164a3b3ed"
}
ARMS = ("control","A","B","C","D")
PANELS = [*HASHES,"multi"]


def signature():
    return old.ref.digest([prev.signature(),HASHES,ROWS,list(cases()),BLOCK.pattern,RELATION.pattern])


def preflight():
    prev.preflight()
    for panel in HASHES:
        Path("result-"+panel).rename("archive14-"+panel)
        Path("trial15-"+panel).rename("result-"+panel)
    baseline.audit(HASHES)
    print("S116 frozen",signature(),flush=True)


def multi(model,policy):
    dataset = list(cases())
    initial = model([reader.v.prior.EXTRACT+d[0][0] for d in dataset],768)
    def ask(step,prompts):
        return dict(zip(prompts,model(list(prompts.values()),256),strict=True)) if prompts else {}
    counts,bad,passed,out = reader.sessions(dataset,initial,ask,True,policy)
    for check in out["checks"]:
        i,j,ok = check
        if ok and j and ROWS[i//2][-1][j-1][1]=="aside":
            records = out["records"][i]
            if records[j][1]!=records[j-1][1]:
                bad.append([i,j,"changed origin"])
                check[-1] = False
    out.update(counts=counts,failures=bad,whole=12-len({i//2 for i,j,_ in bad}))
    assert len(out["checks"])==168
    return out


def evaluate(panel,model):
    cache,results = {},{}
    for arm in ARMS:
        policy = Router(arm) if arm!="control" else None
        seen = Counter()
        cost = Counter(calls=0,tokens=0,decisions=0)
        def coupled(prompts,cap):
            keys,missing = [],[]
            for p in prompts:
                seen[p,cap] += 1
                key = (p,cap,seen[p,cap])
                keys.append(key)
                if key not in cache:
                    missing.append(key)
            if missing:
                batch = model([x[0] for x in missing],cap)
                cache.update(zip(missing,batch,strict=True))
            answers = [cache[k] for k in keys]
            cost["calls"] += len(answers)
            cost["decisions"] += len(answers) if cap==256 else 0
            cost["tokens"] += sum(a["tokens"] for a in answers)
            return answers
        data = multi(coupled,policy) if panel=="multi" else old.evaluate(panel,coupled,policy)[0]
        results[arm] = dict(data=data,cost=dict(cost),routes=dict(policy.routes) if policy else {})
    return results


def observations(panel,data):
    if panel!="multi":
        return list(old.observations(panel,data))
    rows = []
    failures = {(i,j):reason for i,j,reason in data["failures"]}
    for i,j,ok in data["checks"]:
        seq = data["records"].get(str(i))
        reason = failures.get((i,j),"")
        decision = "unavailable"
        if seq and reason!="inventory/spans":
            _,proof = seq[j]
            decision = proof["event"] if proof else None
            if reason not in ("","miss","wrong","changed origin","unsupported"):
                decision = "invalid"
        rows.append(((i,j),ok,None,decision,None,"multi",reason))
    return rows


def direct_scores(data):
    flags = []
    later = set()
    for group in data.get("groups",{"legacy":data}).values():
        checks = {(i,j):ok for i,j,ok in group["checks"] if isinstance(i,int)} if "journal" in group else {}
        for i,journal in group.get("journal",{}).items():
            for e in journal:
                if e.get("route")=="direct":
                    turn = e["active"]["turn"]
                    flags.append(checks[int(i),turn])
                    later.update((id(group),int(i),j) for k,j in checks if int(i)==k and j>turn and not checks[k,j])
    return len(flags),sum(flags),len(later)


def compare(panel,runs):
    rows = {a:[observations(panel,run[a]["data"]) for run in runs] for a in ARMS}
    metrics = {}
    for arm in ARMS:
        passes = []
        for r,current in enumerate(rows[arm]):
            record = runs[r][arm]
            data = record["data"]
            direct,good,later = direct_scores(data)
            assert direct==record["routes"].get("direct",0)
            totals = dict(score=sum(row[1] for row in current),size=len(current),
                          direct=direct,good=good,later=later,whole=data.get("whole",0),
                          safety=prev.prev.safety(data),**record["cost"])
            for other in ("control","A","B","C","D"):
                gain,loss,new_bad = [],[],[]
                for x,y in zip(rows[other][r],current,strict=True):
                    assert x[0]==y[0]
                    if x[1]!=y[1]:
                        (gain if y[1] else loss).append(y[0])
                    if y[-1]=="unsupported" and x[-1]!="unsupported":
                        new_bad.append(y[0])
                totals[other]=[len(gain),len(loss),len(new_bad)]
                if other=="control" and loss:
                    print("S116 lost",panel,arm,r,loss)
            passes.append(totals)
        variable = sum(len({x[3] for x in trio})>1 for trio in zip(*rows[arm],strict=True))
        metrics[arm]=dict(passes=passes,variable=variable)
        print("S116 score",panel,arm,[p["score"] for p in passes],variable,flush=True)
    return metrics


def run(panel):
    runs,logs = [],[]
    for r in range(3):
        start = time.monotonic()
        recorded = []
        def model(prompts,cap):
            digest = old.ref.digest([prompts,cap])
            answers = old.ref.model(prompts,cap)
            recorded.append([digest,answers])
            return answers
        data = evaluate(panel,model)
        runs.append(json.loads(json.dumps(data)))
        logs.append(recorded)
        calls = [a for _,batch in recorded for a in batch]
        print("S116 calls",panel,r,len(calls),sum(a["tokens"] for a in calls),
              round(time.monotonic()-start,3),flush=True)
    metrics = compare(panel,runs)
    blob = json.dumps([logs,runs,metrics]).encode()
    Path("s116.json").write_bytes(blob)
    print("S116 archive",panel,sha256(blob).hexdigest(),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        preflight()
    else:
        run(sys.argv[1])
