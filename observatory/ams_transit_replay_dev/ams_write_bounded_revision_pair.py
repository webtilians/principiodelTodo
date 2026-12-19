"""Shadow AMS write test: bounded protection for a revision and predecessor.
A synthetic independent fixture for source-aware history, not a deletion tool.
Real byte counts of exact JSON records. No retrieval or live state changes.
"""
from collections import Counter
import json
import random

DOMAINS=("building","sprint","parts","catalog","bookings","release")
COST_FMT=dict(ensure_ascii=False,separators=(",",":"))

def cost(row):
    return len(json.dumps(row,**COST_FMT).encode())

def items(order):
    blocks=[]
    for i,area in enumerate(DOMAINS):
        project=f"fixture-{area}"
        other=f"mirror-{area}"
        def row(id,content,src,rev=None,base=None,project=project):
            return dict(project=project,source=src,id=id,revision=rev,prev=base,body=content)
        initial=row("original",f"El documento {area} fija el valor {100+i}.","primary","1")
        revision=row("change",f"La revisión {area} eleva el valor a {120+i}.","primary","2","original")
        independent=row("check",f"El acta de inspección de {area} añade un alcance independiente.","independent","1")
        distract=row("original",f"Un valor de otro proyecto no sustituye al de {area}.","primary","1",project=other)
        broken=row("incomplete",f"Aviso de {area} sin enlace verificable.","independent","2","original")
        filler=row("side",f"Apunte lateral anterior, no valida el cambio de {area}.","other")
        blocks.append((initial,revision,independent,distract,broken,filler))
    if order=="normal":
        seq=[r for a,b,c,d,e,f in blocks for r in (a,d,f,b,e,c)]
    elif order=="late_link":
        seq=[a for a,*_ in blocks]+[r for _,b,c,d,e,f in blocks for r in (d,f,e,b,c)]
    elif order=="no_revision":
        seq=[r for a,_,c,d,e,f in blocks for r in (a,d,f,e,c)]
    else:
        raise ValueError(order)
    return seq,blocks

def identity(r):
    return r["project"],r["source"],r["id"]

def linked(r,retained):
    if not r["prev"] or not r["revision"]: return None
    target=(r["project"],r["source"],r["prev"])
    return next((p for p in retained if identity(p)==target and
                 r["revision"]=="2" and p["revision"]=="1"),None)

def choose(seq,cap,arm):
    retained=[]
    used=0
    peak=0
    for row in seq:
        c=cost(row)
        if c>cap:continue
        retained.append(row)
        used+=c
        pairs=[(p,rev) for rev in retained if (p:=linked(rev,retained)) is not None]
        protect=set()
        if arm=="hard":
            protect={identity(x) for pair in pairs for x in pair}
        if arm=="bounded" and pairs:
            protect={identity(x) for x in pairs[-1]}
        while used>cap:
            victim=next((x for x in retained if identity(x) not in protect),retained[0])
            used-=cost(victim)
            retained.remove(victim)
        assert used==sum(map(cost,retained))<=cap
        peak=max(peak,used)
    return {identity(r) for r in retained},peak

def run():
    totals={}
    for shape in ("normal","late_link","no_revision"):
        seq,blocks=items(shape)
        assert len({identity(x) for x in seq})==len(seq)
        assert all(linked(e,seq) is None for _,_,_,_,e,_ in blocks)
        for f in (50,65,80):
            cap=sum(map(cost,seq))*f//100
            totals[shape,f]={arm:Counter() for arm in ("all","recent","hard","bounded")}
            for seed in range(12):
                # Permute independent domain blocks without changing within-domain evidence order.
                projects=[x[0]["project"] for x in blocks]
                random.Random(seed).shuffle(projects)
                ranks={p:i for i,p in enumerate(projects)}
                ordered=sorted(seq,key=lambda r:ranks[r["project"].removeprefix("mirror-") if False else
                    r["project"].replace("mirror-","fixture-",1)])
                if shape=="late_link":
                    ordered=sorted(ordered,key=lambda r:r["id"]!="original" or r["project"].startswith("mirror-"))
                baseline,_=choose(ordered,cap,"recent")
                for arm,cell in totals[shape,f].items():
                    picked,peak=(set(map(identity,ordered)),sum(map(cost,ordered))) if arm=="all" else choose(ordered,cap,arm)
                    curr={identity(a if shape=="no_revision" else b) for a,b,*_ in blocks}
                    ind={identity(c) for _,_,c,*_ in blocks}
                    pairs=sum({identity(a),identity(b)}<=picked for a,b,*_ in blocks)
                    cell.update(pairs=pairs,current=len(picked&curr),independent=len(picked&ind),
                                independent_lost=len((baseline&ind)-picked),current_lost=len((baseline&curr)-picked),
                                pairs_lost=sum({identity(a),identity(b)}<=baseline and not {identity(a),identity(b)}<=picked
                                               for a,b,*_ in blocks),
                                peak=peak)
    return {f"{x}:{y}":v for (x,y),v in totals.items()}
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
