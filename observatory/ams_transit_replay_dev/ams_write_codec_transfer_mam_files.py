"""Shadow AMS transfer of unchanged revision codec to MAM benchmark files.
Base 72f898b538d88298859d3742f238105853f0996f; head 7113a9df709a75857d75b3d6e4b4c1776249c04e of #384.
Save base/head as fixture1120/1.txt from scripts/mam_s112.py and fixture1130/1.txt from scripts/mam_s113.py.
Head additions: audit1.txt = scripts/mam_s114_audit.py; policy1.txt = scripts/mam_s114_policies.py;
protocol1.txt = docs/MAM_S114_PROTOCOL.md. No fixture contents are embedded here.
"""
from collections import Counter
import json
from pathlib import Path
import random
import sys
import ams_write_real_revision_codecs as codec
import ams_write_bounded_revision_pair as base
import ams_write_reversible_revision_delta as diff

PAIRS=("fixture112","fixture113")
NAMES=("fixture1120","fixture1121","fixture1130","fixture1131","audit1","policy1","protocol1")
MODES=("raw","delta","zlib","combined")

def load(root):
    out=[]
    for n in NAMES:
        origin=n[:-1]
        new=n.endswith("1")
        out.append(dict(project=origin,source="PR384", id="new" if new else "old",
                        revision="2" if new else "1",prev="old" if new and origin in PAIRS else None,
                        body=(root/(n+".txt")).read_bytes().decode("utf-8")))
    return out

def transfer(rows):
    full={m:codec.package(rows,m) for m in MODES}
    costs={}
    for p in PAIRS:
        before,after=[r for r in rows if r["project"]==p]
        base_bytes=len(codec.framed(before,True))
        new_bytes=len(codec.framed(after,True))
        delta_bytes=len(codec.framed(diff.delta(before,after),True))
        selected=min(delta_bytes,new_bytes)
        # Exact byte charge of the new record if the former base is retired.
        n,count=codec.package([after],"combined")
        assert n==new_bytes and count==0
        costs[p]=dict(base=base_bytes,dependent=selected,standalone=new_bytes,
                      materialization_growth=new_bytes-selected,net_removal=base_bytes+selected-new_bytes,
                      copy_then_swap_peak=base_bytes+selected+new_bytes)
    tr={}
    for fraction in (12,18,24,30,50):
        cap=full["raw"][0]*fraction//100
        stats={m:Counter() for m in MODES}
        for seed in range(12):
            ordered=list(rows)
            random.Random(seed).shuffle(ordered)
            for p in PAIRS:
                i,j=[x for x,row in enumerate(ordered) if row["project"]==p]
                ordered[i],ordered[j]=sorted([ordered[i],ordered[j]],key=lambda r:r["revision"])
            control,_=codec.ingest(ordered,cap,"zlib")
            for m,stat in stats.items():
                ids,(n,num_deltas)=codec.ingest(ordered,cap,m)
                stat.update(retained=len(ids),lost_zlib=len(control-ids),gained_zlib=len(ids-control),
                            bytes=n,deltas=num_deltas,
                            pairs=sum({(p,"PR384","old"),(p,"PR384","new")}<=ids for p in PAIRS))
        tr[str(fraction)]=dict(cap=cap,modes=stats)
    return dict(full=full,removal=costs,budgets=tr)
if __name__=="__main__":
    print(json.dumps(transfer(load(Path(sys.argv[1]))),sort_keys=True))
