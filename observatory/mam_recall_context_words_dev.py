"""Specific retrieval test, no trust in search words as an eligibility gate."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord

BASE = Path(__file__).with_name("mam_recall_context_words_dev.py")
ARMS = ("raw", "words", "post", "pre")


def evaluate():
    rows = json.loads(BASE.with_name("mam_recall_context_words_rows_dev.json").read_text())
    bank = json.loads(BASE.with_name("mam_recall_context_words_bank_dev.json").read_text())
    summary = {k: defaultdict(Counter) for k in ARMS}
    trace = []
    for q, docket, round_, cutoff, gold in bank:
        wording = " ".join(x for x in (q, docket, round_) if x)
        safe = {r[0] for r in rows if r[1:3] == [docket, round_] and r[3] <= cutoff}
        assert gold is None or gold in safe
        for seq in (rows, list(reversed(rows))):
            db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
            scoped = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
            try:
                for rid, _, _, date, body in seq:
                    if date > cutoff:
                        continue
                    rec = MemoryRecord(id=rid, content=body, kind=MemoryKind.EPISODIC,
                                       created_at=datetime(2026, 12, 17), importance=.5)
                    db.add(rec, alone=True)
                    if rid in safe:
                        scoped.add(rec, alone=True)
                for k in (1, 2, 4):
                    search = lambda store, query: [x.id for x in store.search(query, top_k=k, record_access=False)]
                    raw, words = search(db, q), search(db, wording)
                    vehicles = {"raw": raw, "words": words, "post": [x for x in words if x in safe],
                                "pre": search(scoped, wording) if safe else []}
                    for arm, packet in vehicles.items():
                        assert len(packet) <= k
                        for metric in ("all", str(k)):
                            c = summary[arm][metric]
                            c.update(n=1, eligible_question=gold is not None, gold_hit=gold in packet,
                                     correct_empty=gold is None and not packet,
                                     exact=(gold in packet and set(packet) <= safe) if gold else not packet,
                                     wrong_scope=not set(packet) <= safe)
                    trace.append(vehicles)
            finally:
                db.close()
                scoped.close()
    return {"arms": summary, "trace": trace}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
