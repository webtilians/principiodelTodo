"""No-inference verification and paired reporting."""
import json
from hashlib import sha256
from pathlib import Path
from scripts import mam_s116 as s


def verify(panel,digest):
    blob = Path("trial16-"+panel,"s116.json").read_bytes()
    assert sha256(blob).hexdigest()==digest
    logs,runs,metrics = json.loads(blob)
    assert len(logs)==len(runs)==3
    for r in range(3):
        iterator = iter(logs[r])
        def model(prompts,cap):
            h,answers = next(iterator)
            assert h==s.old.ref.digest([prompts,cap])
            return answers
        rebuilt = s.evaluate(panel,model)
        assert json.loads(json.dumps(rebuilt))==runs[r] and next(iterator,None) is None
        if panel=="dual":
            for arm,x in runs[r].items():
                rec=x["data"]["groups"]["9"]["records"].get("5")
                if rec:
                    print("S116 travel",arm,r,rec[1])
        if panel=="multi":
            for arm,x in runs[r].items():
                print("S116 phases",arm,r,dict(s.Counter(
                    s.ROWS[i//2][-1][j-1][1] if j else "opening"
                    for i,j,ok in x["data"]["checks"] if ok)))
    assert metrics==s.compare(panel,runs)
    return metrics


def audit(hashes):
    assert set(hashes)==set(s.PANELS)
    data = {p:verify(p,h) for p,h in hashes.items()}
    def var(a):
        return sum(m[a]["variable"] for m in data.values())
    for arm in s.ARMS:
        eligible = arm!="control" and var(arm)<=var("control")
        fewer = True
        for r in range(3):
            def rows(a):
                return [m[a]["passes"][r] for m in data.values()]
            def vector(key,a=arm):
                return [sum(col) for col in zip(*(m[key] for m in rows(a)),strict=True)]
            def total(key,a=arm):
                return sum(m[key] for m in rows(a))
            assert total("size")==1282
            gains,losses,bad = vector("control")
            eligible &= (gains>0 and losses==bad==0 and total("direct")==total("good")
                         and all(x<=y for x,y in zip(vector("safety"),vector("safety","control"))))
            fewer &= total("calls")<total("calls","control")
            new = data["multi"][arm]["passes"][r]
            natural = sum(data[p][arm]["passes"][r]["score"] for p in ("single","dual"))
            print("S116 totals",arm,r,total("score")-natural-new["score"],natural,new["score"],
                  new["whole"],total("score"),gains,losses,vector("safety"))
            print("S116 costs",arm,r,total("calls"),total("tokens"),total("decisions"),
                  total("direct"),total("good"),total("later"))
            if arm in ("B","D"):
                print("S116 paired",arm,r,vector("A" if arm=="B" else "C"))
        print("S116 gate",arm,var(arm),eligible,fewer)
