"""Write-time admission probe, using public fragments and synthetic replay stress.

The policies see only the ingestion stream (not later questions or their labels).
Cost is serialized UTF-8 bytes with source and occurrence, not SQLite disk use.
No real writes are refused. Ranking uses the same hybrid reader in every arm.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from random import Random

from observatory.ams_public_clause_budget_dev import DOCS, QUERIES, tokens
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord

SEEDS = (13, 22, 38, 41, 58, 61, 79, 92)
TOP = 4
ARMS = ("save-all", "recent", "proven-replay", "lexical-novelty")
FRACTIONS = (60, 80)


@dataclass(frozen=True)
class Packet:
    rid: str
    event: str
    source: str
    body: str

    @property
    def wire(self):
        return json.dumps((self.rid, self.event, self.source, self.body),
                          ensure_ascii=False, separators=(",", ":")).encode("utf-8")


ORIGINALS = tuple(Packet(f"{index}:{position}", f"{index}:{position}", url, body)
                  for index, (url, fragments) in enumerate(DOCS.values())
                  for position, (_, body) in enumerate(fragments))
GOLD = {p.event: label for p, label in zip(
    ORIGINALS, (label for _, clauses in DOCS.values() for label, _ in clauses), strict=True)}
BASE_BYTES = sum(len(p.wire) for p in ORIGINALS)


def stream(seed, replay=False, originals=ORIGINALS):
    rng = Random(seed)
    boot = list(originals)
    rng.shuffle(boot)
    if replay:
        for i in range(8):
            p = rng.choice(boot)
            original = next(row for row in originals if row.event == p.event)
            boot.insert(rng.randrange(boot.index(original) + 1, len(boot) + 1),
                        Packet(f"r{i}", original.event, original.source, original.body))
    return boot


def admit(packets, arm, budget):
    if arm == "save-all":
        return tuple(packets)
    kept = []
    used = 0
    for p in packets:
        wire = len(p.wire)
        if arm in {"proven-replay", "source-balance"} and any(
            (p.event, p.source, p.body) == (k.event, k.source, k.body) for k in kept
        ):
            continue
        if arm == "lexical-novelty":
            a = tokens(p.body)
            if a and any(len(a & b) * 2 >= len(a) + len(b - a)
                         for k in kept if (b := tokens(k.body))):
                continue
        if wire > budget:
            continue
        while used + wire > budget:
            idx = 0
            if arm == "source-balance":
                source_bytes = Counter()
                for row in kept:
                    source_bytes[row.source] += len(row.wire)
                source_bytes[p.source] += wire
                idx = max(range(len(kept)), key=lambda i: source_bytes[kept[i].source])
            used -= len(kept.pop(idx).wire)
        kept.append(p)
        used += wire
    assert used == sum(len(k.wire) for k in kept)
    return tuple(kept)


def score(packets, queries=QUERIES, gold=GOLD):
    labels = {p.rid: gold[p.event] for p in packets}
    present = set(labels.values())
    db = ranking_store([MemoryRecord(id=p.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                     content=p.body, created_at=datetime(2026, 12, 16),
                                     metadata={"source": p.source}) for p in packets])
    result = Counter()
    try:
        for _, q, expected in queries:
            retrieved = [labels[r.id] for r in db.search(q, top_k=TOP, record_access=False)]
            ranked = set(retrieved)
            result.update(total=len(expected), retained=len(expected & present),
                          recovered=len(expected & ranked), complete=expected <= ranked,
                          storage_loss=len(expected - present),
                          ranking_loss=len((expected & present) - ranked),
                          irrelevant_rows=sum(label not in expected for label in retrieved),
                          repeated_rows=len(retrieved) - len(ranked))
    finally:
        db.close()
    return result


def evaluate():
    out = {}
    for replay in (False, True):
        for fraction in FRACTIONS:
            budget = BASE_BYTES * fraction // 100
            for arm in ARMS:
                result = Counter()
                for seed in SEEDS:
                    kept = admit(stream(seed, replay), arm, budget)
                    cost = sum(len(p.wire) for p in kept)
                    assert arm == "save-all" or cost <= budget
                    result.update(score(kept))
                    result.update(bytes=cost, budget=budget, occurrences=len(kept))
                out[replay, fraction, arm] = result
    return out


if __name__ == "__main__":
    for key, result in evaluate().items():
        print(key, dict(result))
