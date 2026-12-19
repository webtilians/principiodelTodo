"""AMS DEV: frozen generic Spanish query aliases, no answer-term oracle.
Offline; same source pin as ams_sqlite_wording_stage_controls.py.
Invoke with its four named snapshots and pinned infinito3 on PYTHONPATH.
Glossary is test-authored, not a feature or existing project glossary.
"""
from pathlib import Path
import sys
import re
import json
from datetime import datetime
import ams_sqlite_wording_stage_controls as base

# Domain-wide tokens, no per-question customization or record metadata.
GLOSSARY = {
    "duplicados":"duplicate", "repetido":"repeated", "repetir":"repeat",
    "confianza":"confidence", "importancia":"importance", "antigüedad":"age",
    "historial":"history", "fuente":"source", "origen":"source",
    "proyecto":"project", "búsqueda":"search", "consulta":"query",
    "activo":"active", "olvidado":"forgotten", "restaurar":"restore",
    "recuperar":"retrieve", "preferencias":"preferences",
    "hecho":"fact", "límite":"limit", "presupuesto":"budget",
    "contexto":"context", "proteger":"protect", "registro":"record",
    "consolidar":"consolidate", "ponderación":"weight",
}
EXTRA={
 "pm":[("reinforcement",331,340),("history",524,534),
       ("maintenance",536,548),("winner",550,562),("restore",637,648)]
}
HOLDOUT=(
 ("¿Al repetir un hecho, qué le pasa a la confianza y al recuento?", "How does a repeated fact affect confidence and the counter?", ("merge","reinforcement")),
 ("¿Se conserva el historial cuando un dato reemplaza a otro?", "Can I still get the history after one fact supersedes another?", ("lineage","history")),
 ("¿Qué pasa al consolidar duplicados y cuál de ellos sobrevive?", "What happens when maintenance consolidates duplicates and which record wins?", ("consolidate","winner")),
 ("¿Puedo restaurar un registro olvidado y volver a tenerlo activo?", "Can a forgotten record be restored to active status?", ("softDocs","restore")),
 ("¿Cómo evita consolidar juntos intervalos distintos del dispositivo?", "How does maintenance avoid merging distinct observed device intervals?", ("consolidate","maintenance")),
 ("¿Qué filtro aplica la búsqueda antes del límite y qué tamaño usa por defecto?", "Which filters does search apply before the limit and what default does recall use?", ("query","recall")),
)
TOKEN=re.compile(r"[^\W\d_]+",re.UNICODE)
def expand(q,locale):
    if locale != "es": return q
    terms=dict.fromkeys(GLOSSARY[t.casefold()] for t in TOKEN.findall(q) if t.casefold() in GLOSSARY)
    return q+" "+" ".join(terms) if terms else q

assert expand("origen de consulta", "en")=="origen de consulta"
assert expand("consultable sin registro2", "es")=="consultable sin registro2 record"  # token delimiters
assert expand("MAM-S1.19", "es")=="MAM-S1.19"
assert expand("confianza Confianza", "es")=="confianza Confianza confidence"

def run(root):
    pieces={k:[*v,*EXTRA.get(k,[])] for k,v in base.PIECES.items()}
    texts={k:(root/(k+".py")).read_text().splitlines() for k in pieces}
    rows=[(id,k,a,b,"\n".join(texts[k][a-1:b])) for k,v in pieces.items() for id,a,b in v]
    tally={}
    per_query=[]
    for arm in ("original","glossary"):
        tally[arm]={lang:dict(top8=0,top16=0,flat=0,term_union=0,evidence=0) for lang in ("es","en")}
    for order in (rows,rows[::-1]):
        db=base.SQLiteCognitiveMemoryStore(":memory:",base.HashEmbeddingProvider(dimensions=128))
        keyed={}
        for row in order:
            m=base.MemoryRecord(row[4],base.MemoryKind.USER_MODEL,0.5,confidence=0.5,created_at=datetime(2026,1,1))
            keyed[db.add(m,alone=True).id]=row
        assert len(keyed)==len(rows)
        for i,(es,en,pair) in enumerate(HOLDOUT):
            needed=set(pair)
            fits=base.size([r for r in rows if r[0] in needed])<=1050
            for lang,q in (("es",es),("en",en)):
                outcome={}
                for arm,query in (("original",q),("glossary",expand(q,lang))):
                    ranked=[keyed[m.id] for m in db.search(query,top_k=16,record_access=False)]
                    assert len(ranked)<=16
                    flat=base.pack(ranked,1050)
                    union=base.alternatives(query,ranked,1050,"term_union")
                    assert all(base.size(x)<=1050 for x in (flat,union))
                    stats=tally[arm][lang]
                    outcome[arm]={k:sorted(needed & {r[0] for r in subset}) for k,subset in
                                  (("top8",ranked[:8]),("top16",ranked),("flat",flat),("term_union",union))}
                    for k,v in outcome[arm].items(): stats[k]+=len(v)==2
                    stats["evidence"]+=len(outcome[arm]["term_union"])
                if lang=="en": assert outcome["original"]==outcome["glossary"]
                per_query.append(dict(query=i+1,lang=lang,order=order is rows,fits=fits,**outcome))
        db.close()
    return dict(tallies=tally,details=per_query)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
