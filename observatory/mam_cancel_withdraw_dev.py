"""DEV2 synthetic transition check, not a production policy resolver."""
from collections import Counter
from dataclasses import dataclass, replace
import json


@dataclass(frozen=True)
class Notice:
    rid: str
    kind: str
    issued: int
    known: int
    effective: int
    value: str = ""
    target: str = ""
    scope: str = "delivery"
    authority: str = "lead"


A=Notice("a","value",1,1,1,"digital")
B=Notice("b","value",2,2,5,"papel")
C=Notice("c","cancel",3,3,4,target="b")
W=Notice("w","withdraw",6,6,6,target="b")
R=Notice("r","value",7,7,7,"digital")
# Expected IDs preserve evidence for the surviving value or the gap.
CASES=(
    ((A,B),7,4,("digital",("a",))),
    ((A,B),7,5,("papel",("b",))),
    ((A,B,C),7,7,("digital",("a","c"))),
    ((A,B,C),3,3,("digital",("a",))),
    ((A,B,C),2,7,("papel",("b",))),
    ((A,B,replace(C,effective=5)),7,5,("digital",("a","c"))),
    ((A,B,replace(C,known=7)),6,6,("papel",("b",))),
    ((A,B,replace(C,known=7)),7,6,("digital",("a","c"))),
    ((A,B,W),7,5,("papel",("b",))),
    ((A,B,W),7,6,("unconfirmed",("b","w"))),
    ((A,B,replace(C,issued=6,known=6)),7,7,("papel",("b",))),
    ((A,B,replace(W,scope="signature")),7,7,("papel",("b",))),
    ((A,B,replace(W,authority="observer")),7,7,("papel",("b",))),
    ((A,B,replace(W,target="other")),7,7,("papel",("b",))),
    ((A,B,W,R),7,7,("digital",("r",))),
    ((A,B,R,replace(W,issued=8,known=8,effective=8)),8,8,("digital",("r",))),
    ((A,B,replace(W,target="a")),7,7,("papel",("b",))),
)
ARMS=("revive","gap","typed")


def choose(rows, cutoff, at, arm):
    visible={r.rid:r for r in rows if r.known<=cutoff and r.issued<=cutoff and
             r.scope=="delivery" and r.authority=="lead"}
    activation=lambda r:max(r.issued,r.effective)
    valid_values=[r for r in visible.values() if r.kind=="value" and activation(r)<=at]
    transitions=[]
    for r in visible.values():
        target=visible.get(r.target)
        if r.kind not in ("cancel","withdraw") or not target or target.kind!="value":
            continue
        time=activation(r)
        if time>at or r.issued<target.issued:
            continue
        if arm=="typed" and ((r.kind=="cancel" and time>activation(target)) or
                             (r.kind=="withdraw" and time<activation(target))):
            continue
        transitions.append((r,target,time))
    ignored=set()
    gaps=[]
    for r,target,time in transitions:
        if arm=="revive" or (arm=="typed" and r.kind=="cancel"):
            ignored.add(target.rid)
        else:
            gaps.append((r,target,max(time,activation(target))))
    if arm=="typed":
        def was_current(target,time):
            candidates=(r for r in valid_values if r.rid not in ignored and activation(r)<=time)
            return max(candidates,key=lambda r:(activation(r),r.rid),default=None)==target
        gaps=[(r,target,time) for r,target,time in gaps if was_current(target,time)]
    events=[((activation(r),0,r.rid),r.value,(r.rid,))
            for r in valid_values if r.rid not in ignored]
    events.extend(((time,1,r.rid),"unconfirmed",(target.rid,r.rid))
                  for r,target,time in gaps if time<=at)
    if not events:
        return "unconfirmed",()
    _,value,ids=max(events)
    if arm in ("typed","revive") and value!="unconfirmed":
        canceled=[(activation(source),source.rid) for source,target,_ in transitions
                  if target.rid in ignored and activation(target)>=activation(visible[ids[0]])]
        if canceled:
            ids=ids+(max(canceled)[1],)
    return value,ids


def evaluate():
    out={arm:Counter(exact=0,unproved_restoration=0) for arm in ARMS}
    for rows,cutoff,at,expected in CASES:
        for order in (rows,rows[::-1]):
            for arm in ARMS:
                actual=choose(order,cutoff,at,arm)
                assert len(actual[1])<=2
                out[arm]["exact"]+=actual==expected
                out[arm]["unproved_restoration"]+=expected[0]=="unconfirmed" and actual[0]!="unconfirmed"
    return {"cases":len(CASES),"runs_per_arm":2*len(CASES),"arms":out}


if __name__=="__main__":
    print(json.dumps(evaluate(),sort_keys=True,indent=2))
