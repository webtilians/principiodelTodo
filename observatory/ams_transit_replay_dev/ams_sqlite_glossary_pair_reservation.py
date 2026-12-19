"""Compare two-passage reservation with unchanged ranking and byte budget.
Run alongside ams_sqlite_glossary_holdout.py against its pinned snapshots.
No gold labels are used by the selectors. Gold ceiling is for diagnosis only.
"""
from collections import defaultdict
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import ams_sqlite_glossary_holdout as fixture

base=fixture.base
CAP=1050

def paired(q, ranked, fallback, arm):
    aliases={fixture.GLOSSARY[t.casefold()] for t in fixture.TOKEN.findall(q)
             if t.casefold() in fixture.GLOSSARY}
    if not aliases:
        return fallback, False
    terms=[set(re.findall(r"[a-z_]+",r[4].lower())) & aliases for r in ranked]
    pairs=[]
    for i,j in combinations(range(len(ranked)),2):
        a,b=ranked[i],ranked[j]
        if base.size([a,b])>CAP:
            continue
        if arm=="guarded" and (a[1]==b[1] or not terms[i]-terms[j] or not terms[j]-terms[i]):
            continue
        if not (terms[i] or terms[j]):
            continue
        score=(len(terms[i]|terms[j]), i<4, a[1]!=b[1], -(i+j),-i,-j)
        pairs.append((score,i,j))
    if not pairs:
        return fallback,False
    _,i,j=max(pairs)
    keep={i,j}
    # Fill remaining space without altering candidate order.
    for k in range(len(ranked)):
        if k not in keep and base.size([r for t,r in enumerate(ranked) if t in keep|{k}])<=CAP:
            keep.add(k)
    return [r for t,r in enumerate(ranked) if t in keep],True

def run(root):
    pieces={k:[*v,*fixture.EXTRA.get(k,[])] for k,v in base.PIECES.items()}
    texts={k:(root/(k+".py")).read_text().splitlines() for k in pieces}
    rows=[(id,k,a,b,"\n".join(texts[k][a-1:b])) for k,v in pieces.items() for id,a,b in v]
    tally=defaultdict(lambda:dict(pairs=0,evidence=0,lost=0,added=0,used=0))
    detail=[]
    for order in (rows,rows[::-1]):
        db=base.SQLiteCognitiveMemoryStore(":memory:",base.HashEmbeddingProvider(dimensions=128))
        keyed={}
        for row in order:
            m=base.MemoryRecord(row[4],base.MemoryKind.USER_MODEL,0.5,confidence=0.5,created_at=datetime(2026,1,1))
            keyed[db.add(m,alone=True).id]=row
        assert len(keyed)==len(rows)
        for i,(q,_,pair) in enumerate(fixture.HOLDOUT):
            needed=set(pair)
            for use_glossary in (False,True):
                expanded=fixture.expand(q,"es") if use_glossary else q
                ranked=[keyed[m.id] for m in db.search(expanded,top_k=16,record_access=False)]
                assert len(ranked)<=16
                fallback=base.alternatives(expanded,ranked,CAP,"term_union")
                gold=needed & {r[0] for r in fallback}
                oracle=[r for r in ranked if r[0] in needed]
                can_pair=len(oracle)==2 and base.size(oracle)<=CAP
                current={}
                for arm in ("term_union","pair_first","guarded"):
                    chosen,used=(fallback,False) if arm=="term_union" else paired(q,ranked,fallback,arm)
                    assert base.size(chosen)<=CAP and all(r in ranked for r in chosen)
                    hits=needed & {r[0] for r in chosen}
                    stats=tally[f"{use_glossary}:{arm}"]
                    stats["pairs"]+=len(hits)==2
                    stats["evidence"]+=len(hits)
                    stats["lost"]+=len(gold-hits)
                    stats["added"]+=len(hits-gold)
                    stats["used"]+=used
                    current[arm]=sorted(hits)
                detail.append(dict(i=i+1,forward=order is rows,gloss=use_glossary,reachable=can_pair,**current))
        db.close()
    assert sum(x["reachable"] for x in detail if x["gloss"])==4
    return dict(tallies=tally,details=detail)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
