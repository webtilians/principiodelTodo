"""Shadow AMS: test if reserving a predecessor can avoid current/source losses.
Uses existing frozen revision fixture without altering it. Both guard arms only
use resident records for reservation; global fallback may reload the reference.
The reference cache is not charged to the measured cap, so there is no claim
that keeping a full second in-memory index would fit production storage.
"""
from collections import Counter
import json
import random

import ams_write_bounded_revision_pair as base

def total(rows):
    return sum(map(base.cost,rows))

def normal(rows,cap):
    start=0
    size=total(rows)
    while size>cap:
        size-=base.cost(rows[start])
        start+=1
    return rows[start:]

def keep_kind(r,roles_known):
    # When metadata is missing, every item counts: this is a strict fallback.
    return not roles_known or r["source"]!="other"

def reserve(rows,cap,floor):
    found=[(p,rev) for rev in rows if (p:=base.linked(rev,rows)) is not None]
    if not found or total(found[-1])>cap:return normal(rows,cap)
    keep=floor|{base.identity(r) for r in found[-1]}
    if not floor<={base.identity(r) for r in rows}:return normal(rows,cap)
    if total([r for r in rows if base.identity(r) in keep])>cap:return normal(rows,cap)
    result=list(rows)
    size=total(result)
    while size>cap:
        i=next((i for i,r in enumerate(result) if base.identity(r) not in keep),None)
        assert i is not None
        size-=base.cost(result.pop(i))
    return result

def current(rows,roles_known):
    return {base.identity(r) for r in rows if keep_kind(r,roles_known)}

def policy(seq,cap,mode,roles_known):
    retained=[]
    baseline=[]
    proposed=applied=fell_back=0
    for row in seq:
        if base.cost(row)>cap:continue
        baseline=normal([*baseline,row],cap)
        pool=[*retained,row]
        local=normal(pool,cap)
        ref=baseline if mode=="mirror" else local
        floor=current(ref,roles_known)
        candidate=reserve(pool,cap,floor)
        if mode=="recent":retained=local
        else:
            if candidate!=local: proposed+=1
            if floor<=current(candidate,roles_known):
                retained=candidate
                applied+=candidate!=local
            elif floor<=current(local,roles_known):
                retained=local
            else:
                # A global shadow reset isn't invisible or free. Charge number of
                # reference records not available at all in the resident pool.
                assert mode=="mirror"
                fell_back+=len({base.identity(x) for x in baseline}-{base.identity(x) for x in pool})
                retained=list(baseline)
        assert total(retained)<=cap
    assert mode!="mirror" or current(baseline,roles_known)<=current(retained,roles_known)
    return {base.identity(x) for x in retained},dict(proposed=proposed,applied=applied,shadow_reset=fell_back)

def run():
    report={}
    for shape in ("normal","late_link","no_revision"):
        seq,blocks=base.items(shape)
        for frac in (50,65,80):
            cap=total(seq)*frac//100
            for known in (True,False):
                counters={a:Counter() for a in ("recent","local","mirror")}
                for seed in range(12):
                    projects=[x[0]["project"] for x in blocks]
                    random.Random(seed).shuffle(projects)
                    rank={p:i for i,p in enumerate(projects)}
                    ordered=sorted(seq,key=lambda r:rank[r["project"].replace("mirror-","fixture-",1)])
                    if shape=="late_link":
                        ordered=sorted(ordered,key=lambda r:r["id"]!="original" or r["project"].startswith("mirror-"))
                    ref,_=policy(ordered,cap,"recent",known)
                    relevant={base.identity(x) for x in seq if keep_kind(x,known)}
                    for a,counts in counters.items():
                        retained,stats=policy(ordered,cap,a,known)
                        counts.update(stats)
                        counts.update(loss=len((ref&relevant)-retained),
                                      pairs=sum({base.identity(x),base.identity(y)}<=retained for x,y,*_ in blocks))
                report[f"{shape}:{frac}:{known}"]=counters
    return report
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
