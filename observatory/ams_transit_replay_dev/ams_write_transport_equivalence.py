"""Shadow-only AMS admission: distinguish transport spelling from content.
Synthetic controls; no production writes, deletions, or private input.
Equal byte budget charges each retained raw delivery, not a compressed proxy.
"""
from collections import Counter
import json
import random

def message(source, stream, event, rev, value, style=0):
    obj=dict(source=source,stream=stream,event=event,rev=rev,body=value)
    if style==1:
        return json.dumps(obj,ensure_ascii=True,indent=1).encode()
    if style==2:
        return json.dumps(dict(reversed(list(obj.items()))),ensure_ascii=False,
                          separators=(",",":")).encode()
    return json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()

def identity(raw, mode):
    d=json.loads(raw)
    prefix=tuple(d[k] for k in ("source","stream","event","rev"))
    if not all(isinstance(s,str) and s for s in prefix): return None
    if mode=="wire": return (*prefix,raw)
    body=d["body"]
    if mode=="squash": body=" ".join(body.split())
    return (*prefix,body)

def fixture():
    # Gold labels represent evidence, never sent to selectors. Repeated IDs
    # without proof (missing revision) deliberately remain separate.
    good=[]
    copies=[]
    for i,body in enumerate(("café","if ready:\n    go()","x  y","ñ del día",
                              "entrada  A","valor\n  final","text A","estado pendiente")):
        tag=f"r{i}"
        args=("pc","inbox",tag,"1",body)
        good.append((tag,message(*args)))
        for style in (0,1,2): copies.append((tag,message(*args,style=style)))
    for i,body in ((1,"if ready:\ngo()"),(2,"x y"),(4,"entrada A"),(5,"valor\n final")):
        good.append((f"ambig{i}",message("pc","inbox",f"r{i}","1",body)))
    good.extend([
        ("revision",message("pc","inbox","r0","2","café")),
        ("origin",message("phone","inbox","r0","1","café")),
        ("stream",message("pc","log","r0","1","café")),
        ("unknown_a",message("pc","inbox","no-rev",None,"igual")),
        ("unknown_b",message("pc","inbox","no-rev",None,"igual")),
    ])
    return good,copies

def admit(order,budget,mode):
    kept=[]
    used=0
    for label,raw in order:
        if mode!="all" and len(raw)>budget: continue
        key=identity(raw,mode) if mode in ("wire","decoded","squash") else None
        if key is not None and any(x[2]==key for x in kept): continue
        while mode!="all" and used+len(raw)>budget:
            used-=len(kept.pop(0)[1])
        kept.append((label,raw,key))
        used+=len(raw)
    assert mode=="all" or used<=budget
    return {x[0] for x in kept},used

def run():
    good,copies=fixture()
    assert len({label for label,_ in good})==len(good)==17
    by_label=dict(good)
    for label,raw in copies:
        assert identity(raw,"decoded")==identity(by_label[label],"decoded")
    for label,raw in good:
        if label.startswith("ambig"):
            old=by_label["r"+label[-1]]
            assert identity(raw,"decoded")!=identity(old,"decoded")
            assert identity(raw,"squash")==identity(old,"squash")
    budgets=[sum(len(x[1]) for x in good)*f//100 for f in (60,80,100)]
    metrics={}
    for replays in (False,True):
        for budget in budgets:
            cells={mode:Counter() for mode in ("all","recent","wire","decoded","squash")}
            for seed in range(12):
                seq=[*good,*(copies if replays else ())]
                random.Random(seed).shuffle(seq)
                reference,_=admit(seq,budget,"recent")
                for mode,cell in cells.items():
                    kept,used=admit(seq,budget,mode)
                    cell.update(retained=len(kept),lost_vs_recent=len(reference-kept),
                                gained_vs_recent=len(kept-reference),bytes=used,
                                altered=sum(x.startswith("ambig") for x in kept),
                                origins=sum(x in kept for x in ("origin","stream","revision","unknown_a","unknown_b")))
            metrics[f"{replays}:{budget}"]=cells
    return metrics
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
