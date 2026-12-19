"""Ablate missing-partner reads with resident pair handling held fixed.

Frozen prior two corpora, ranks and byte caps. Compare per question and
order, not just totals; a fetched record can crowd out unrelated evidence.
"""
from collections import Counter
from datetime import datetime
import json

from observatory.ams_revision_flat_five_dev import FRONTS
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_read_pair_dev import BUDGETS, choose
from observatory.ams_revision_redundant_read_dev import choose_resident
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord


def compare(query, ranked, groups, index, cap, expected):
    full, _, reads, _ = choose_resident(query, ranked, lambda g: groups.get(g, ()), index, cap)
    resident, _, _, _ = choose_resident(query, ranked, lambda _: (), index, cap)
    hybrid, _, _ = choose(query, ranked, {}, cap, "hybrid")
    before, after = set(resident) & expected, set(full) & expected
    return Counter(queries=1, reads=reads, gained=len(after - before),
                   lost=len(before - after), changed=full != resident,
                   improved=len(after) > len(before), worsened=len(after) < len(before),
                   completed=expected <= after, resident_completed=expected <= before,
                   resident_evidence=len(before), fetched_evidence=len(after),
                   hybrid_evidence=len(set(hybrid) & expected), possible=len(expected))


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
                        out.setdefault((domain, cap, kind), Counter()).update(
                            compare(q, ranked, groups, index, cap, expected))
            finally:
                db.close()
    return out


if __name__ == "__main__":
    print(json.dumps({"-".join(map(str, k)): v for k, v in evaluate().items()},
                     sort_keys=True))
