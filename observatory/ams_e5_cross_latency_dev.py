"""Local latency measurement, warm CPU session and cold query vectors.

Fixed in-memory corpus, no network, startup, durable I/O or generation.
Measure sequential and batched inference separately from lexical packing.
"""
from datetime import datetime
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from observatory.ams_e5_local_dev import LocalE5
from observatory.ams_e5_cross_scope_dev import CASES, interleave, slots
from observatory.ams_pg_revision_transfer_dev import PACKETS
from observatory.ams_revision_flat_five_dev import FRONTS, flat_coverage
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

ARMS = ("wide", "split-serial", "split-batch")


def summary(seq):
    return {"p50_ms": round(median(seq) / 1e6, 3),
            "p95_ms": round(sorted(seq)[ceil(.95 * len(seq)) - 1] / 1e6, 3)}


def measure(e5, repeats=5):
    rows = (*PACKETS, *(r for _, corpus, _ in FRONTS for r in corpus))
    payload = {r.rid: r for r in rows}
    questions = [tuple(f"{scope}: {q}" for scope, q, _ in direction)
                 for case in CASES for direction in (case, tuple(reversed(case)))]
    e5.role = "passage"
    e5.precompute("passage", (r.body for r in rows))
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=e5)
    times = {arm: {k: [] for k in ("retrieve", "pack", "total")} for arm in ARMS}
    batch_differences = 0

    def execute(arm, parts):
        full = "; ".join(parts)
        for query in (*parts, full):
            e5.cache.pop(("query", query), None)
        def search(query, k):
            return [r.id for r in db.search(query, top_k=k, record_access=False)]
        start = perf_counter_ns()
        if arm == "wide":
            candidates = search(full, 10)
        else:
            if arm == "split-batch":
                e5.precompute("query", parts)
            candidates = interleave([search(q, k) for q, k in zip(parts, slots(len(parts)), strict=True)])
        ranked = perf_counter_ns()
        ids, size, _ = flat_coverage(full, [payload[rid] for rid in candidates], 525)
        stop = perf_counter_ns()
        return (tuple(candidates), ids, size), (ranked - start, stop - ranked, stop - start)

    try:
        for r in rows:
            db.add(MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                created_at=datetime(2026, 12, 16), content=r.body,
                                metadata={"source": r.source}), alone=True)
        e5.role = "query"
        for arm in ARMS:
            execute(arm, questions[0])  # warm model; subsequent requests evict their query vectors
        for rep in range(repeats):
            for i, parts in enumerate(questions):
                outcomes = {}
                offset = (rep+i) % len(ARMS)
                for arm in (*ARMS[offset:], *ARMS[:offset]):
                    outcomes[arm], dt = execute(arm, parts)
                    for key, value in zip(times[arm], dt, strict=True):
                        times[arm][key].append(value)
                batch_differences += outcomes["split-serial"] != outcomes["split-batch"]
    finally:
        db.close()

    return {"samples_per_arm": repeats * len(questions), "batch_result_differences": batch_differences,
            "result": {arm: {key: summary(seq) for key, seq in stats.items()}
                       for arm, stats in times.items()}}


if __name__ == "__main__":
    print(json.dumps(measure(LocalE5(Path(sys.argv[1]))), sort_keys=True))
