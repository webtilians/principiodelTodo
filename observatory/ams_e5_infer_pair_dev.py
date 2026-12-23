"""Ablate provided topic labels; keep wire content and candidate ranking fixed."""
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys

from observatory.ams_e5_chapter_pair_dev import pair
from observatory.ams_e5_local_dev import LocalE5
from observatory.ams_e5_rust_transfer_dev import ROWS, CASES
from observatory.ams_pg_paraphrase_ceiling_dev import PARAPHRASES
from observatory.ams_pg_revision_transfer_dev import PACKETS, CASES as PG_CASES
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_flat_five_dev import flat_coverage
from observatory.ams_revision_read_pair_dev import packet
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord


def labels(keys, *, unique=True):
    counts=Counter(keys.values())
    return {rid:k if k and (not unique or counts[k]==2) else "" for rid,k in keys.items()}


def reciprocal(rows, vectors):
    closest={}
    for r in rows:
        scores=[(sum(a*b for a,b in zip(vectors[r.rid],vectors[s.rid],strict=True)),s.rid)
                for s in rows if s.rid!=r.rid]
        if scores:
            similarity, partner=max(scores)
            if similarity>=.80:
                closest[r.rid]=partner
    return {r.rid:"|".join(sorted((r.rid,closest[r.rid])))
            if r.rid in closest and closest.get(closest[r.rid])==r.rid else "" for r in rows}


def partition_pairs(mapping):
    groups=defaultdict(list)
    for rid,key in mapping.items():
        if key:
            groups[key].append(rid)
    return {tuple(sorted((a,b))) for ids in groups.values() for pos,a in enumerate(ids) for b in ids[pos+1:]}


def evaluate(e5):
    totals, edges={},{}
    pg=tuple((kind,q,ids) for (kind,_,ids),q in zip(PG_CASES,PARAPHRASES,strict=True))
    for corpus,rows,cases in (("rust",ROWS,CASES),("pg",PACKETS,pg)):
        e5.precompute("passage",(r.body for r in rows))
        e5.precompute("query",(q for _,q,_ in cases))
        payload={r.rid:r for r in rows}
        source={r.rid:r.source for r in rows}
        generic=dict.fromkeys(payload,"generic-document")
        mappings={"typed":{r.rid:r.group for r in rows},
                  "source":labels(source),"reciprocal":reciprocal(
                      rows,{r.rid:e5.cache["passage",r.body] for r in rows}),
                  "generic-naive":labels(generic,unique=False),"generic-bounded":labels(generic)}
        truth=partition_pairs(mappings["typed"])
        for arm,mapping in mappings.items():
            found=partition_pairs(mapping)
            edges[f"{corpus}-{arm}"]={"proposed":len(found),"in_fixture":len(found&truth),"fixture_pairs":len(truth)}
        for seed in SEEDS:
            db=SQLiteCognitiveMemoryStore(":memory:",embedding_provider=e5)
            try:
                e5.role="passage"
                for r in stream(seed,originals=rows):
                    db.add(MemoryRecord(id=r.rid,kind=MemoryKind.EPISODIC,importance=.5,
                                        created_at=datetime(2026,12,16),content=r.body,
                                        metadata={"source":r.source}),alone=True)
                e5.role="query"
                for kind,q,wanted in cases:
                    ranked=[payload[r.id] for r in db.search(q,top_k=5,record_access=False)]
                    aligned={name:[replace(r, group=mapping[r.rid]) for r in ranked]
                             for name,mapping in mappings.items()}
                    assert all([packet(r) for r in reranked]==[packet(r) for r in ranked]
                               for reranked in aligned.values())
                    for cap in (355,525):
                        base=flat_coverage(q,ranked,cap)[:2]
                        anchors=set(base[0])&wanted
                        arms={"coverage":base}
                        arms.update((name,pair(q,rr,base,cap,"gated")) for name,rr in aligned.items())
                        for name,(ids,size) in arms.items():
                            found=set(ids)&wanted
                            assert size<=cap
                            totals.setdefault(f"{corpus}-{cap}-{kind}-{name}",Counter()).update(
                                cases=1,expected=len(wanted),evidence=len(found),complete=found==wanted,
                                gained=len(found-anchors),lost=len(anchors-found),changed=tuple(ids)!=tuple(base[0]))
            finally:
                db.close()
    return {"quality":totals,"pairs":edges}


if __name__=="__main__":
    print(json.dumps(evaluate(LocalE5(Path(sys.argv[1]))),sort_keys=True,indent=2))
