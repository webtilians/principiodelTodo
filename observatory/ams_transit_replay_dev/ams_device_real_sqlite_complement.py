"""Offline AMS DEV: compare actual SQLite ranks with query-complement packing.
Run: PYTHONPATH=<pinned-src> python ams_device_real_sqlite.py <directory with four pinned .py snapshots>
Source and store pin: 55d810da999c119127232fcfc17a66920f764c44.
Exact passages and frozen queries from previous #329 tests. No network or personal memory.
"""
from datetime import datetime
import json
from pathlib import Path
import sys
import re
from collections import defaultdict
from infinito3.persistent_memory import SQLiteCognitiveMemoryStore,HashEmbeddingProvider
from infinito3.types import MemoryRecord,MemoryKind

PIECES={
 "openclaw_inbox":[("edit",17,19),("iType",71,73),("iDelay",68,71),("iDedupe",249,257),("iRedact",165,170),("iClear",297,302),("split",20,23)],
 "remote_device_api":[("apiType",82,82),("apiDedupe",988,993),("apiRedact",926,933),("apiLimit",105,109)],
 "remote_device_chat":[("size",41,45),("continue",85,90),("chatLegacy",120,122)],
 "remote_device_phone":[("phoneLimits",34,44),("phoneReject",89,97)],
}
QUESTIONS=[
 ("late edits and deletion once the conversation episode is handed over; edit event type on Device API",("edit","apiType")),
 ("duplicate event on ingestion and server; what is returned when the event id already exists",("iDedupe","apiDedupe")),
 ("message text suppressed when secret at the PC and server",("iRedact","apiRedact")),
 ("chat conversation split into parts and allowed quote text budget",("split","size")),
 ("how are continued episode messages counted; split texts fit as several events",("split","continue")),
 ("time unsent text waits on disk and when messages lose their body after handover",("iDelay","iClear")),
 ("what maximum phone notification field is and how the reader refuses it",("phoneLimits","phoneReject")),
]
def size(rows):
    return len(json.dumps([r[1:] for r in rows],ensure_ascii=False,separators=(",",":")).encode())
def pack(ranked,cap):
    out=[]
    for r in ranked:
        if size(out+[r])<=cap: out.append(r)
    return out

def alternatives(query,ranked,cap,arm):
    stop={"and","the","a","is","how","what","when","to","its","of","on","an","as","at","in","once","are"}
    q=set(re.findall(r"[a-z_]{2,}",query.lower()))-stop
    bit={s:1<<i for i,s in enumerate(sorted(q))}
    def tokens(r):
        return sum(bit.get(t,0) for t in set(re.findall(r"[a-z_]{2,}",r[4].lower())))
    masks=list(map(tokens,ranked))
    costs=[size([r])-1 for r in ranked] # encoded single row plus inter-row comma
    weights=[1000//(i+2) for i in range(len(ranked))]
    best=None
    def visit(i,n,indices,coverage,prior,files):
        nonlocal best
        if arm=="top_required" and (not indices or indices[0]!=0): pass
        else:
            score=(coverage.bit_count(),prior,len(files),-n,tuple(-j for j in indices))
            if best is None or score>best[0]: best=score,indices
        for j in range(i,len(ranked)):
            if n+costs[j] <= cap:
                visit(j+1,n+costs[j],indices+(j,),coverage|masks[j],prior+weights[j],files|{ranked[j][1]})
    if arm=="top_required":
        if not ranked or size([ranked[0]])>cap:return pack(ranked,cap)
        visit(1,1+costs[0],(0,),masks[0],weights[0],{ranked[0][1]})
    else: visit(0,1,(),0,0,set())
    return [ranked[j] for j in best[1]]
def run(root):
    sources={m:(root/(m+".py")).read_text().splitlines() for m in PIECES}
    rows=[(id,m,a,b,"\n".join(sources[m][a-1:b])) for m,p in PIECES.items() for id,a,b in p]
    tally={cap:defaultdict(lambda:dict(pairs=0,evidence=0,lost_pair=0,added_pair=0,lost_evidence=0,added_evidence=0))
           for cap in (450,750,1050)}
    for ordered in (rows,rows[::-1]):
        db=SQLiteCognitiveMemoryStore(":memory:",HashEmbeddingProvider(dimensions=128))
        keyed={}
        for row in ordered:
            node=MemoryRecord(row[4],MemoryKind.USER_MODEL,0.5,confidence=0.5,created_at=datetime(2026,1,1))
            kept=db.add(node,alone=True)
            keyed[kept.id]=row
        assert len(db.all())==len(rows)
        for q,pair in QUESTIONS:
            needed=set(pair)
            ranked=[keyed[r.id] for r in db.search(q,top_k=16,record_access=False)]
            for cap,stats in tally.items():
                flat=pack(ranked,cap)
                ref=needed&{r[0] for r in flat}
                for arm in ("flat","term_union","top_required"):
                    chosen=flat if arm=="flat" else alternatives(q,ranked,cap,arm)
                    assert size(chosen)<=cap and all(r in ranked for r in chosen)
                    hits=needed&{r[0] for r in chosen}
                    t=stats[arm]
                    t["pairs"]+=len(hits)==2
                    t["evidence"]+=len(hits)
                    t["lost_pair"]+=len(ref)==2 and len(hits)!=2
                    t["added_pair"]+=len(ref)!=2 and len(hits)==2
                    t["lost_evidence"]+=len(ref-hits)
                    t["added_evidence"]+=len(hits-ref)
        db.close()
    return dict(cases=14,by_budget=tally)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
