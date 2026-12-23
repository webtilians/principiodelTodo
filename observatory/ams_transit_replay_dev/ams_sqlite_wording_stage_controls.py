"""Offline AMS DEV: compare actual SQLite ranks with query-complement packing.
Run: PYTHONPATH=<pinned-src> python ams_device_real_sqlite.py <directory with four pinned .py snapshots>
Source and store pin: 55d810da999c119127232fcfc17a66920f764c44.
Input aliases: memory.py=docs/INFINITO_3_MEMORY.md; adaptive.py=docs/ADAPTIVE_CONTEXT_S5_PROTOCOL.md;
engine.py=src/infinito3/engine.py; pm.py=src/infinito3/persistent_memory.py.
New source domain: memory implementation and design documents; English exact and Spanish paraphrase. No network or personal memory.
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
 "memory":[("weights",34,44),("hash",46,49),("merge",66,68),("lineage",107,111),("softDocs",115,125),("consolidate",132,135)],
 "adaptive":[("sBudget",10,16),("sGate",18,22),("route",53,60),("prefix",62,70),("pOrder",77,80)],
 "engine":[("recall",150,158),("packet",164,167),("question",169,175),("gate",177,186)],
 "pm":[("similarity",395,405),("query",430,434),("softImpl",574,585),("retention",599,607),("protection",610,614)],
}
PAIRS=[
 (("weights of lexical overlap vector similarity and prior access in the score",
   "¿Cuánto pesan las palabras, la similitud vectorial y las consultas anteriores?"),("weights","similarity")),
 (("soft forget retention importance protects low value memories remain restorable",
   "¿Qué se queda recuperable y qué importancia lo protege si aplico el olvido reversible?"),("softDocs","softImpl")),
 (("retention weights importance confidence age and access and protect importance cutoff",
   "¿Cómo se pondera la decisión y qué umbral impide archivar una nota valiosa?"),("retention","protection")),
 (("engine recall top k search passes memory candidates and context budget tokens",
   "¿Cuántos recuerdos busca por defecto y cómo llegan al límite de contexto?"),("recall","packet")),
 (("store a mixed question and statement retry the memory gate on declarative sentences",
   "Si pregunto algo y además cuento un hecho, ¿se descarta el mensaje o se puede guardar?"),("question","gate")),
 (("real MCP recall route visible records and how prefix is fitted to token budget",
   "En la prueba S5, ¿qué recuerdos ve el conector y cómo reduce el texto que entrega?"),("route","prefix")),
 (("hybrid packer equal 2000 tokens project recency and candidate gate p95",
   "¿Qué combina H y qué debe cumplir para considerarse candidato?"),("sBudget","sGate")),
]
EN_PARA=[
 "Which things affect ranking, and what share comes from matched words, numerical resemblance and earlier reads?",
 "Can I recover archived entries, and can valuable entries escape being shelved?",
 "How are notes rated for being kept, and which numerical threshold shields important ones?",
 "How many notes can the assistant pull on a lookup and what limits their inclusion in the prompt?",
 "If a question also mentions something true, will that sentence still be logged?",
 "Which notes are visible to the connector benchmark and how does its output fit the allowed space?",
 "What parts are combined in H and what test does it have to satisfy to advance?",
]
ES_ANCHORED=[
 "¿Cuánto pesan en el score lexical overlap, vector similarity y prior access?",
 "¿Qué dice soft forget sobre restore y qué protege importance?",
 "¿Cómo se pondera retention y cómo actúa protect_importance?",
 "¿Cuántos memory_candidates toma recall según top_k y qué pasa con context_budget_tokens?",
 "Si una question incluye statements, ¿cómo memory_gate decide guardarla?",
 "En la prueba real MCP recall, ¿qué raw records ve y cómo se aplica CONTEXT_HEADER y el presupuesto?",
 "¿Qué combina hybrid packer a 2,000 GPT-2 input tokens y qué límite p95 tiene el candidate?",
]
FORMS=("literal_en","paraphrase_es","paraphrase_en","technical_anchors_es")
QUESTIONS=[(form,query,pair) for i,(variants,pair) in enumerate(PAIRS)
           for form,query in zip(FORMS,(*variants,EN_PARA[i],ES_ANCHORED[i]))]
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
    tally={f: {cap:defaultdict(lambda:dict(pairs=0,evidence=0,lost_pair=0,added_pair=0,lost_evidence=0,added_evidence=0))
           for cap in (450,750,1050)} for f in FORMS}
    candidate={form:dict(top8=0,top16=0,unfit=0,available_but_not_packed=0) for form in FORMS}
    for ordered in (rows,rows[::-1]):
        db=SQLiteCognitiveMemoryStore(":memory:",HashEmbeddingProvider(dimensions=128))
        keyed={}
        for row in ordered:
            node=MemoryRecord(row[4],MemoryKind.USER_MODEL,0.5,confidence=0.5,created_at=datetime(2026,1,1))
            kept=db.add(node,alone=True)
            keyed[kept.id]=row
        assert len(db.all())==len(rows)
        for form,q,pair in QUESTIONS:
            needed=set(pair)
            ranked=[keyed[r.id] for r in db.search(q,top_k=16,record_access=False)]
            available=needed<={r[0] for r in ranked}
            candidate[form]["top8"]+=needed<={r[0] for r in ranked[:8]}
            candidate[form]["top16"]+=available
            fits=size([r for r in rows if r[0] in needed])<=1050
            candidate[form]["unfit"]+=not fits
            candidate[form]["available_but_not_packed"]+=bool(available and fits and not needed<={r[0] for r in pack(ranked,1050)})
            for cap,stats in tally[form].items():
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
    return dict(cases=56,candidates=candidate,by_budget=tally)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
