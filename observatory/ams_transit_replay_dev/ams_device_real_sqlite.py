"""Offline AMS DEV using real pinned SQLiteCognitiveMemoryStore.search.
Run: PYTHONPATH=<pinned-src> python ams_device_real_sqlite.py <directory with four pinned .py snapshots>
Source and store pin: 55d810da999c119127232fcfc17a66920f764c44.
Exact passages and frozen queries from previous #329 tests. No network or personal memory.
"""
from datetime import datetime
import json
from pathlib import Path
import sys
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
def run(root):
    sources={m:(root/(m+".py")).read_text().splitlines() for m in PIECES}
    rows=[(id,m,a,b,"\n".join(sources[m][a-1:b])) for m,p in PIECES.items() for id,a,b in p]
    tally={cap:{k:dict(pairs=0,evidence=0,unfit=0,missing_candidate=0,packing_miss=0)
                for k in (8,16)} for cap in (450,750,1050)}
    top_pair={8:0,16:0}
    for ordered in (rows,rows[::-1]):
        db=SQLiteCognitiveMemoryStore(":memory:",HashEmbeddingProvider(dimensions=128))
        keyed={}
        for row in ordered:
            node=MemoryRecord(row[4],MemoryKind.USER_MODEL,0.5,confidence=0.5,created_at=datetime(2026,1,1))
            kept=db.add(node,alone=True)
            assert kept.id not in keyed
            keyed[kept.id]=row
        assert len(db.all())==len(rows)
        for q,pair in QUESTIONS:
            needed=set(pair)
            real=[r for r in rows if r[0] in needed]
            for k in (8,16):
                ranked=[keyed[r.id] for r in db.search(q,top_k=k,record_access=False)]
                available=needed<={r[0] for r in ranked}
                top_pair[k]+=available
                for cap,stats in tally.items():
                    t=stats[k]
                    hit=needed&{r[0] for r in pack(ranked,cap)}
                    t["evidence"]+=len(hit)
                    if len(hit)==2: t["pairs"]+=1
                    elif size(real)>cap: t["unfit"]+=1
                    elif not available:t["missing_candidate"]+=1
                    else:t["packing_miss"]+=1
        db.close()
    assert all(v["pairs"]+v["unfit"]+v["missing_candidate"]+v["packing_miss"]==14
               for b in tally.values() for v in b.values())
    return dict(cases=14,top_pairs=top_pair,by_budget=tally)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
