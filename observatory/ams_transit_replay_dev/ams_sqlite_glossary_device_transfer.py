"""Cross-domain replay of the unchanged AMS pair reservation in Spanish.
Four Device API code snapshots from 55d810da999c119127232fcfc17a66920f764c44.
Run offline with their module basenames and pinned infinito3 on PYTHONPATH.
The seven Device API pairs already exist in the device replay; the Spanish
questions below are new, and were written before running the comparisons.
"""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import ams_device_real_sqlite as corpus
import ams_sqlite_glossary_holdout as glossary
import ams_sqlite_glossary_pair_reservation as reservation

base=glossary.base
ES=(
 "¿Se tiene en cuenta una edición o un borrado cuando la conversación ya se envió? ¿Qué clase de evento lo representa?",
 "Si el mismo aviso se procesa dos veces, ¿qué hace el receptor y qué responde el servidor?",
 "Si el texto contiene un secreto, ¿en qué momento se oculta en el ordenador y en el servidor?",
 "¿Cómo se parte una conversación larga y cuánto texto de las citas se admite?",
 "Si una conversación continúa en varios envíos, ¿cómo se cuenta el número de mensajes?",
 "¿Cuánto espera el texto antes de enviarse y cuándo se vacía el cuerpo tras la entrega?",
 "¿Hasta cuánto puede ocupar un campo de una notificación del móvil y cómo se rechaza si se pasa?",
)
CAP=1050

def run(root):
    sources={m:(root/(m+".py")).read_text().splitlines() for m in corpus.PIECES}
    rows=[(id,m,a,b,"\n".join(sources[m][a-1:b]))
          for m,p in corpus.PIECES.items() for id,a,b in p]
    tally=defaultdict(lambda:dict(pairs=0,evidence=0,lost=0,added=0,
                                  lost_pairs=0,top_pair=0,reachable=0,used=0))
    detail=[]
    for ordered in (rows,rows[::-1]):
        db=base.SQLiteCognitiveMemoryStore(":memory:",base.HashEmbeddingProvider(dimensions=128))
        keyed={}
        for row in ordered:
            node=base.MemoryRecord(row[4],base.MemoryKind.USER_MODEL,0.5,
                                   confidence=0.5,created_at=datetime(2026,1,1))
            kept=db.add(node,alone=True)
            assert kept.id not in keyed
            keyed[kept.id]=row
        for i,((q_en,pair),q) in enumerate(zip(corpus.QUESTIONS,ES)):
            needed=set(pair)
            # Existing English reference wording: diagnostic only and never mixed into Spanish ranking.
            en=[keyed[m.id] for m in db.search(q_en,top_k=16,record_access=False)]
            ep=[r for r in en if r[0] in needed]
            ref=tally["english_diagnostic"]
            ref["top_pair"]+=len(ep)==2
            ref["reachable"]+=len(ep)==2 and base.size(ep)<=CAP
            ref["pairs"]+=needed<={r[0] for r in base.alternatives(q_en,en,CAP,"term_union")}
            for expanded in (False,True):
                query=glossary.expand(q,"es") if expanded else q
                ranked=[keyed[m.id] for m in db.search(query,top_k=16,record_access=False)]
                fallback=base.alternatives(query,ranked,CAP,"term_union")
                gold=needed & {r[0] for r in fallback}
                candidates=[r for r in ranked if r[0] in needed]
                current={"i":i+1,"forward":ordered is rows,"glossary":expanded,
                         "alias_active":query!=q,"stage":len(candidates)}
                for arm in ("term_union","pair_first","guarded"):
                    chosen,used=(fallback,False) if arm=="term_union" else reservation.paired(q,ranked,fallback,arm)
                    assert base.size(chosen)<=CAP and all(r in ranked for r in chosen)
                    hits=needed & {r[0] for r in chosen}
                    stats=tally[f"{expanded}:{arm}"]
                    stats["pairs"]+=len(hits)==2
                    stats["evidence"]+=len(hits)
                    stats["lost"]+=len(gold-hits)
                    stats["added"]+=len(hits-gold)
                    stats["lost_pairs"]+=len(gold)==2 and len(hits)!=2
                    stats["top_pair"]+=len(candidates)==2
                    stats["reachable"]+=len(candidates)==2 and base.size(candidates)<=CAP
                    stats["used"]+=used
                    current[arm]=sorted(hits)
                detail.append(current)
        db.close()
    assert len(detail)==28
    return dict(tallies=tally,details=detail)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
