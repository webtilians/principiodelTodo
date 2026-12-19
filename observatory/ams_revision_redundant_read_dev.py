"""Measure whether a certified pair already in top four needs another lookup.

The complete-pair index is supplied from the same immutable corpus snapshot
as the ranking. A group label alone is insufficient. DEV; no remote timing.
"""
from collections import Counter
from datetime import datetime
import json

from observatory.ams_revision_flat_five_dev import FRONTS
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_read_pair_dev import BUDGETS, CUE, choose
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord


def choose_resident(query, ranked, fetch, index, cap):
    pivot = next((p for p in ranked[:2] if p.group), None) if CUE.search(query) else None
    if pivot is None:
        return (*choose(query, ranked, {}, cap, "hybrid"), False)
    ids = index.get(pivot.group)
    resident = {r.rid: r for r in ranked if r.group == pivot.group}
    skip = bool(ids and len(ids) == len(set(ids)) == 2 and
                pivot.rid in ids and all(rid in resident for rid in ids))
    pair = tuple(resident[rid] for rid in ids) if skip else fetch(pivot.group)
    chosen, size, lookup = choose(query, ranked, {pivot.group: pair}, cap, "pair")
    return chosen, size, 0 if skip else lookup, skip


def evaluate():
    out = {}
    for domain, corpus, queries in FRONTS:
        groups = {r.group: tuple(p for p in corpus if r.group == p.group)
                  for r in corpus if r.group}
        index = {g: tuple(r.rid for r in rows) for g, rows in groups.items() if len(rows) == 2}
        payload = {r.rid: r for r in corpus}
        for seed in SEEDS:
            db = ranking_store([MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                            created_at=datetime(2026, 12, 16), content=r.body,
                                            metadata={"source": r.source})
                                for r in stream(seed, originals=corpus)])
            try:
                for kind, q, expected in queries:
                    ranked = [payload[r.id] for r in db.search(q, top_k=4, record_access=False)]
                    for cap in BUDGETS:
                        old_ids, old_size, old_reads = choose(q, ranked, groups, cap, "pair")
                        fetched = []
                        def fetch(group):
                            fetched.append(group)
                            return groups.get(group, ())
                        ids, size, reads, skip = choose_resident(q, ranked, fetch, index, cap)
                        assert len(fetched) == reads and old_reads == reads + skip
                        out.setdefault((domain, cap), Counter()).update(
                            questions=1, old_reads=old_reads, new_reads=reads,
                            differences=(old_ids, old_size) != (ids, size),
                            evidence=len(set(ids) & expected), complete=expected <= set(ids))
            finally:
                db.close()
    return out


if __name__ == "__main__":
    print(json.dumps({f"{domain}-{cap}": row for (domain, cap), row in evaluate().items()},
                     sort_keys=True))
