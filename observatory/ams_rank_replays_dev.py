"""Measure replay occupancy before top-k on public fixture, not a live index."""
from datetime import datetime
import json

from observatory.ams_equal_budget_dev import BUDGETS, _pack
from observatory.ams_evidence_first_dev import CASES
from observatory.ams_shadow_source_replay import Grant
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus


def shadow_groups(pool, scope, *, unsafe_text_only=False):
    """Build read-only search representatives with a separate eligible alias map.

    Safety in this lab is a property of supplied grants and current captured
    records, not an implementation of persistent index invalidation.
    """
    seen, groups = {}, {}
    for record, grant in pool:
        if grant.scope != scope or not grant.authorized or record.status != MemoryStatus.ACTIVE:
            continue
        key = None
        if unsafe_text_only:
            key = (scope, record.content)
        elif grant.verified_origin and all(grant.verified_origin):
            key = (scope, grant.verified_origin, record.content)
        if key is not None and key in seen:
            groups[seen[key]].append(record.id)
        else:
            groups[record.id] = [record.id]
            if key is not None:
                seen[key] = record.id
    return groups


def ranking_store(records):
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    for record in records:
        db.add(record, alone=True)
    return db


def evaluate():
    out = []
    for scope, rows, queries in CASES:
        labels, grants = {}, {}
        originals = {}
        for rid, body, url, criteria, origin in rows:
            originals[rid] = MemoryRecord(id=rid, content=body, kind=MemoryKind.EPISODIC,
                                          created_at=datetime(2026, 12, 16), importance=0.5,
                                          metadata={"source": url})
            labels[rid] = criteria
            grants[rid] = Grant(scope, verified_origin=origin)
        groups = shadow_groups([(r, grants[r.id]) for r in originals.values()], scope)
        assert sorted(rid for ids in groups.values() for rid in ids) == sorted(originals)
        full = ranking_store(originals.values())
        compact = ranking_store(originals[rid] for rid in groups)
        try:
            for name, query, expected in queries:
                for k in (3, 5):
                    plain = full.search(query, top_k=k, record_access=False)
                    contracted = compact.search(query, top_k=k, record_access=False)
                    # Preserve the full-index ordering for a non-competitive
                    # decomposition control. It examines an extra candidate.
                    deeper = full.search(query, top_k=min(k + 1, len(originals)), record_access=False)
                    owner = {alias: rep for rep, ids in groups.items() for alias in ids}
                    next_unique = []
                    used = set()
                    for r in deeper:
                        if owner[r.id] in used or len(next_unique) == k:
                            continue
                        next_unique.append(r)
                        used.add(owner[r.id])
                    for arm, ranked, request_limit in (
                        ("full", plain, k), ("shadow", contracted, k),
                        ("extra_one_diagnostic", next_unique, min(k + 1, len(originals))),
                    ):
                        candidates = [r.id for r in ranked]
                        present = set().union(*(labels[rid] for rid in candidates))
                        for budget in BUDGETS:
                            ids, size = _pack([(r, grants[r.id]) for r in ranked], "hybrid_verified", budget)
                            found = set().union(*(labels[rid] for rid in ids))
                            assert len(candidates) <= k and size <= budget and set(ids) <= set(candidates)
                            out.append(dict(scope=scope, query=name, k=k, budget=budget, arm=arm,
                                            search_limit=request_limit, calls=1, initial=candidates,
                                            packet=ids, bytes=size, required=sorted(expected),
                                            found=sorted(found & expected), absent=sorted(expected - present),
                                            packing_loss=sorted((expected & present) - found),
                                            complete=expected <= found))
                # Both search views leave every original source openable by ID
                # in the full lab store; the alias map isn't part of the packet.
                assert all(full.get(rid).content == row.content for rid, row in originals.items())
        finally:
            compact.close()
            full.close()
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
