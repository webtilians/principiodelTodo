"""Shadow AMS sensitivity: incorrect 'side note' metadata.
Frozen revision fixture and exact admission bytes. Perturb metadata, not content.
The independent and current identities for scoring never enter the selector.
"""
from collections import Counter
import json
import random

import ams_write_bounded_revision_pair as base
import ams_write_revision_relevance_floor as guard

def candidates(order,cap,labels):
    retained=[]
    proposals=0
    protected_proxy=lambda r: base.identity(r) not in labels
    for row in order:
        if base.cost(row)>cap:continue
        pool=[*retained,row]
        local=guard.normal(pool,cap)
        floor={base.identity(r) for r in local if protected_proxy(r)}
        changed=guard.reserve(pool,cap,floor)
        assert floor<={base.identity(x) for x in changed}
        proposals+=changed!=local
        retained=changed
    return set(map(base.identity,retained)),proposals

def run():
    report={}
    for shape in ("normal","late_link"):
        seq,blocks=base.items(shape)
        lateral={base.identity(r) for r in seq if r["source"]=="other"}
        current={base.identity(b) for _,b,*_ in blocks}
        independent={base.identity(c) for _,_,c,*_ in blocks}
        for frac in (50,65,80):
            cap=guard.total(seq)*frac//100
            for field,target in (("current",current),("independent",independent)):
                for mistakes in (0,1,2,6):
                    stats=Counter()
                    for seed in range(12):
                        projects=[x[0]["project"] for x in blocks]
                        random.Random(seed).shuffle(projects)
                        rank={p:i for i,p in enumerate(projects)}
                        order=sorted(seq,key=lambda r:rank[r["project"].replace("mirror-","fixture-",1)])
                        if shape=="late_link":
                            order=sorted(order,key=lambda r:r["id"]!="original" or r["project"].startswith("mirror-"))
                        control,_=base.choose(order,cap,"recent")
                        # Chosen independently of stream permutation. Corruption
                        # is deterministic; it is not selected by outcomes.
                        flagged=set(random.Random(700+seed).sample(sorted(target),mistakes))
                        labels=lateral|flagged
                        chosen,n=candidates(order,cap,labels)
                        pairs=sum({base.identity(a),base.identity(b)}<=chosen for a,b,*_ in blocks)
                        lost=(control-chosen)-lateral
                        stats.update(pairs=pairs,applied=n,real_lost=len(lost),
                                     current_lost=len(lost&current),independent_lost=len(lost&independent),
                                     affected=int(bool(lost)),
                                     lost_but_flagged=len(lost&flagged),
                                     retained_critical=len(chosen&(current|independent)))
                    report[f"{shape}:{frac}:{field}:{mistakes}"]=stats
    return report
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
