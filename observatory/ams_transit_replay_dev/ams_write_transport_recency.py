"""Shadow-only replay equivalence: isolate recency refresh from wire cost.
The admission control is previous checked-in exact-decoded rule. Mixed styles
still cost the original bytes. No summarization or whitespace normalization.
"""
from collections import Counter
import json
import random

import ams_write_transport_equivalence as prior

ARMS=("first","refresh","smallest","both")
def variant(order,budget,mode):
    kept=[]
    used=0
    for label,raw in order:
        if len(raw)>budget: continue
        key=prior.identity(raw,"decoded")
        idx=next((i for i,x in enumerate(kept) if key is not None and x[2]==key),None)
        if idx is not None:
            incoming=raw
            old=kept[idx]
            if mode not in ("smallest","both") or len(raw)>=len(old[1]):
                incoming=old[1]
            new=(old[0],incoming,key)
            assert prior.identity(incoming,"decoded")==key
            used+=len(incoming)-len(old[1])
            if mode in ("refresh","both"):
                kept.pop(idx)
                kept.append(new)
            else:
                kept[idx]=new
        else:
            while used+len(raw)>budget:
                used-=len(kept.pop(0)[1])
            kept.append((label,raw,key))
            used+=len(raw)
        assert used==sum(len(x[1]) for x in kept)<=budget
    return {x[0] for x in kept},used

def run():
    good,copies=prior.fixture()
    caps=[sum(len(x[1]) for x in good)*f//100 for f in (60,80,100)]
    metrics={}
    for shape in ("clean","mixed","tail-control","repeat-tail"):
        for cap in caps:
            cells={mode:Counter() for mode in ARMS}
            for seed in range(12):
                seq=[*good,*(copies if shape=="mixed" else ())]
                random.Random(seed).shuffle(seq)
                if shape=="repeat-tail":
                    # Simulate one noisy identity being retried late; no score
                    # assumes that the retries make its underlying fact useful.
                    seq.extend(x for x in copies if x[0]=="r0")
                if shape in ("tail-control","repeat-tail"):
                    seq.extend((f"late{i}",prior.message("pc","inbox",f"late{i}","1",
                               "independent newer record "+str(i))) for i in range(5))
                recent,_=prior.admit(seq,cap,"recent")
                old=prior.admit(seq,cap,"decoded")
                for arm,cell in cells.items():
                    kept,used=variant(seq,cap,arm)
                    if arm=="first" or shape=="clean":
                        assert (kept,used)==old
                    cell.update(retained=len(kept),bytes=used,
                                lost_vs_first=len(old[0]-kept),gained_vs_first=len(kept-old[0]),
                                lost_vs_recent=len(recent-kept),gained_vs_recent=len(kept-recent),
                                late_source=sum(x in kept for x in ("origin","stream","revision","unknown_a","unknown_b")),
                                variants=sum(x.startswith("ambig") for x in kept),
                                noisy=int("r0" in kept))
            metrics[f"{shape}:{cap}"]=cells
    return metrics

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
