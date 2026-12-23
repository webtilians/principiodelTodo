"""Prior pair test with a stronger flat arm at five available evidence records.

The pair route uses one ranking call returning four rows and at most one
additional record fetch. The flat routes use one ranking call returning five.
Same byte cap and serializer. This contrasts work units, not benchmark latency.
"""
from collections import Counter
from datetime import datetime
from itertools import combinations

from observatory.ams_public_clause_budget_dev import tokens
from observatory.ams_rank_replays_dev import ranking_store
from observatory.ams_revision_pair_budget_dev import PACK, QUESTIONS, SEEDS, stream
from observatory.ams_revision_read_pair_dev import BUDGETS, MIXED, choose, packet
from observatory.ams_ubuntu_pair_transfer_dev import CASES, PACKETS
from src.infinito3.types import MemoryKind, MemoryRecord

PY_QUERIES = tuple((group, q, expected) for group, rows in QUESTIONS.items()
                   for _, q, expected in rows) + tuple(("mixed", q, expected) for _, q, expected in MIXED)
FRONTS = (("python", PACK, PY_QUERIES), ("ubuntu", PACKETS, CASES))


def flat_coverage(q, ranked, cap):
    terms = tokens(q)
    costs = [len(packet(p)) for p in ranked]
    covers = [terms & tokens(p.body) for p in ranked]
    choices = []
    for n in range(len(ranked) + 1):
        for ids in combinations(range(len(ranked)), n):
            cost = sum(costs[i] for i in ids)
            if cost <= cap:
                coverage = len(set().union(*(covers[i] for i in ids)))
                # Prefer better-ranked items when coverage ties, before size.
                prior = sum(1 << (len(ranked) - 1 - i) for i in ids)
                choices.append(((coverage, prior, -cost), ids, cost))
    _, result, size = max(choices)
    return tuple(ranked[i].rid for i in result), size, 0


def evaluate_flat():
    out = {}
    for domain, corpus, queries in FRONTS:
        groups = {r.group: tuple(p for p in corpus if r.group == p.group)
                  for r in corpus if r.group}
        payload = {r.rid: r for r in corpus}
        for seed in SEEDS:
            db = ranking_store([MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                            created_at=datetime(2026, 12, 16), content=r.body,
                                            metadata={"source": r.source})
                                for r in stream(seed, originals=corpus)])
            try:
                for kind, q, expected in queries:
                    ranking = {k: [payload[r.id] for r in db.search(q, top_k=k, record_access=False)]
                               for k in (4, 5)}
                    for cap in BUDGETS:
                        methods = (
                            ("hybrid4", choose(q, ranking[4], groups, cap, "hybrid"), 4),
                            ("hybrid5", choose(q, ranking[5], groups, cap, "hybrid"), 5),
                            ("cover5", flat_coverage(q, ranking[5], cap), 5),
                            ("pair4", choose(q, ranking[4], groups, cap, "pair"), 4),
                            ("guard4", choose(q, ranking[4], groups, cap, "lexical-guard"), 4),
                        )
                        for arm, (ids, size, lookup), limit in methods:
                            assert limit + lookup <= 5 and size <= cap
                            found = set(ids)
                            out.setdefault((domain, cap, arm, kind), Counter()).update(
                                good=len(found & expected), evidence=len(expected), complete=expected <= found,
                                queries=1, inspected=limit + lookup, lookups=lookup, calls=1 + lookup, bytes=size)
            finally:
                db.close()
    return out


if __name__ == "__main__":
    combined = {}
    for (domain, cap, arm, kind), result in evaluate_flat().items():
        combined.setdefault((domain, cap, arm), Counter()).update(result)
    for key, result in combined.items():
        print(key, dict(result))
