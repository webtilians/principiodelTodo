"""Selection-only probe: no candidate fanout and no gold endpoints in selection."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys

from observatory.ams_e5_local_dev import LocalE5
from observatory.ams_e5_rust_transfer_dev import ROWS, CASES, greedy
from observatory.ams_pg_paraphrase_ceiling_dev import PARAPHRASES
from observatory.ams_pg_revision_transfer_dev import PACKETS, CASES as PG_CASES
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_flat_five_dev import flat_coverage
from observatory.ams_revision_read_pair_dev import packet
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

ADD = re.compile(r"\b(?:y|además|también|junto con)\b", re.I)


def pair(q, ranked, baseline, cap, arm):
    ids, used = baseline
    if not ids or (arm == "gated" and not ADD.search(q)):
        return ids, used
    anchor = next(r for r in ranked if r.rid in ids)
    if not anchor.group:
        return ids, used
    # If already covered, leave the original selection exactly intact.
    if any(r.rid in ids and r.rid != anchor.rid and r.group == anchor.group for r in ranked):
        return ids, used
    for companion in ranked:
        if companion.rid in ids or companion.group != anchor.group:
            continue
        if arm == "append":
            cost = len(packet(companion))
            if used + cost <= cap:
                return (*ids, companion.rid), used + cost
            continue
        forced = {anchor.rid, companion.rid}
        spent = len(packet(anchor)) + len(packet(companion))
        if spent > cap:
            continue
        for r in ranked:
            if r.rid in ids and r.rid not in forced and spent + len(packet(r)) <= cap:
                spent += len(packet(r))
                forced.add(r.rid)
        return tuple(r.rid for r in ranked if r.rid in forced), spent
    return ids, used


def evaluate(e5):
    totals = {}
    pg = tuple((kind, q, ids) for (kind, _, ids),q in zip(PG_CASES,PARAPHRASES,strict=True))
    for corpus, rows, cases in (("rust",ROWS,CASES),("pg",PACKETS,pg)):
        e5.precompute("passage",(r.body for r in rows))
        e5.precompute("query",(q for _,q,_ in cases))
        payload = {r.rid:r for r in rows}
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
                    for cap in (355,525):
                        base=flat_coverage(q,ranked,cap)[:2]
                        anchors=set(base[0])&wanted
                        arms={"coverage":base,"greedy":greedy(ranked,cap)}
                        arms.update((name,pair(q,ranked,base,cap,name))
                                    for name in ("append","reserve","gated"))
                        for name,(ids,size) in arms.items():
                            assert size<=cap and set(ids)<={r.rid for r in ranked}
                            assert name!="append" or set(ids)>=set(base[0])
                            found=set(ids)&wanted
                            totals.setdefault(f"{corpus}-{cap}-{kind}-{name}",Counter()).update(
                                cases=1,expected=len(wanted),evidence=len(found),complete=found==wanted,
                                gained=len(found-anchors),lost=len(anchors-found),changed=tuple(ids)!=tuple(base[0]))
            finally:
                db.close()
    return totals


if __name__=="__main__":
    print(json.dumps(evaluate(LocalE5(Path(sys.argv[1]))),sort_keys=True,indent=2))
