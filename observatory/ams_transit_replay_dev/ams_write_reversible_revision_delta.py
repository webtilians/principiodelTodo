"""Shadow AMS: revision-only reversible text deltas, no relevance labels.
A retained revision is independently decodable after eviction of its base.
Charges the actual UTF-8 bytes for every framed record, including delta fields.
"""
from collections import Counter
import json
import random

import ams_write_bounded_revision_pair as base

def wire(row):
    return json.dumps(row,ensure_ascii=False,separators=(",",":")).encode()+b"\n"

def delta(previous,current):
    a=previous["body"]
    b=current["body"]
    start=0
    while start<min(len(a),len(b)) and a[start]==b[start]:start+=1
    end=0
    while end<min(len(a),len(b))-start and a[-1-end]==b[-1-end]:end+=1
    out={k:v for k,v in current.items() if k!="body"}
    out["delta"]=[start,end,b[start:len(b)-end]]
    return out

def pack(rows,use_delta):
    records=[]
    decoded=[]
    for r in rows:
        prior=base.linked(r,decoded) if use_delta else None
        if prior is not None:
            dr=delta(prior,r)
            records.append(dr if len(wire(dr))<len(wire(r)) else r)
        else:
            records.append(r)
        decoded.append(r)
    payload=b"".join(wire(r) for r in records)
    actual=[]
    for chunk in payload.split(b"\n")[:-1]:
        r=json.loads(chunk)
        if "delta" in r:
            p=base.linked(r,actual)
            assert p is not None
            start,end,middle=r.pop("delta")
            assert start+end<=len(p["body"])
            r["body"]=p["body"][:start]+middle+(p["body"][-end:] if end else "")
        actual.append(r)
    assert actual==rows
    return len(payload),sum(int("delta" in r) for r in records)

def admit(seq,cap,compress):
    rows=[]
    max_delta=materialized=0
    for r in seq:
        trial=[*rows,r]
        size,sim=pack(trial,compress)
        while size>cap and trial:
            removed=trial.pop(0)
            prev_size=size
            size,next_sim=pack(trial,compress)
            if sim>next_sim and any(base.linked(x,[removed]) for x in trial):
                materialized+=1
            sim=next_sim
            if not compress:assert size<prev_size
        assert size<=cap
        rows=trial
        max_delta=max(max_delta,sim)
    cost,count=pack(rows,compress)
    return {base.identity(x) for x in rows},cost,count,materialized,max_delta

def documents(shape):
    seq,blocks=base.items("normal")
    if shape=="short":return seq,blocks
    # Positive control: verbose templates contain the same exact boilerplate
    # on either side of a genuinely changed value, including Unicode.
    for a,b,*_ in blocks:
        pre=f"Informe de seguimiento del proyecto {a['project']}. " + ("Validación de alcance y procedencia. "*4)
        post=" Se conservará la revisión previa para auditoría. "*3
        a["body"]=pre+a["body"]+post
        b["body"]=pre+b["body"]+post
    return seq,blocks

def run():
    report={}
    for shape in ("short","verbose_control"):
        seq,blocks=documents(shape)
        for frac in (50,65,80):
            cap=sum(len(wire(x)) for x in seq)*frac//100
            for placement in ("normal","late_link"):
                counters={a:Counter() for a in ("raw","delta")}
                for seed in range(12):
                    projects=[x[0]["project"] for x in blocks]
                    random.Random(seed).shuffle(projects)
                    rank={p:i for i,p in enumerate(projects)}
                    ordered=sorted(seq,key=lambda r:rank[r["project"].replace("mirror-","fixture-",1)])
                    if placement=="late_link":
                        ordered=sorted(ordered,key=lambda r:r["id"]!="original" or r["project"].startswith("mirror-"))
                    control,*_=admit(ordered,cap,False)
                    for arm,stats in counters.items():
                        pick,n,count,material,peak=admit(ordered,cap,arm=="delta")
                        pairs=sum({base.identity(x),base.identity(y)}<=pick for x,y,*_ in blocks)
                        stats.update(pairs=pairs,retained=len(pick),lost=len(control-pick),added=len(pick-control),
                                     bytes=n,stored_deltas=count,materialized=material,max_deltas=peak)
                report[f"{shape}:{frac}:{placement}"]=counters
    return report
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
