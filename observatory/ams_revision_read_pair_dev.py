"""Probe delayed read selection after hard write priority was rejected.

All originals remain. Freeze two UTF-8 response budgets, eight orders and
three question strata. Prefer only if retrieval gains do not hide losses
in any stratum versus ordinary hybrid, on both budgets. DEV only.
"""
from collections import Counter
from datetime import datetime
import re

from observatory.ams_revision_pair_budget_dev import PACK, QUESTIONS, SEEDS, stream
from observatory.ams_rank_replays_dev import ranking_store
from observatory.ams_public_clause_budget_dev import tokens
from src.infinito3.types import MemoryKind, MemoryRecord

BUDGETS = (355, 525)
MIXED = (
    ("g-w", "Qué cambió en Path.glob con los errores de escaneo y qué devuelve Path.walk para enlaces", {"glob-old", "glob-new", "walk"}),
    ("u-t", "¿Qué se recomendó en lugar de utcnow y cómo acepta una zona fromtimestamp?", {"utc-old", "utc-new", "timestamp"}),
    ("s-b", "Cómo cambió el control de transacciones SQLite frente al anterior y si backup funciona con otros clientes", {"sql-old", "sql-new", "backup"}),
)
CUE = re.compile(r"\b(?:cambi[oó]|antes|anterior|frente|en lugar|desde|sustitu\w+)\b", re.I)


def packet(row):
    return f"[{row.rid} | {row.source}] {row.body}\n".encode("utf-8")


def choose(query, ranked, by_group, budget, arm):
    if arm == "lexical-guard":
        base, base_size, _ = choose(query, ranked, by_group, budget, "hybrid")
        proposed, proposed_size, lookups = choose(query, ranked, by_group, budget, "pair")
        records = {row.rid: row for row in ranked}
        for group in by_group.values():
            records.update((row.rid, row) for row in group)
        q = tokens(query)

        def covered(ids):
            return q & set().union(*(tokens(records[rid].body) for rid in ids))

        if covered(base) <= covered(proposed):
            return proposed, proposed_size, lookups
        return base, base_size, lookups
    chosen, cost, lookups = [], 0, 0
    if arm == "pair" and CUE.search(query):
        pivot = next((p for p in ranked[:2] if p.group), None)
        if pivot:
            lookups = 1
            pair = tuple(by_group.get(pivot.group, ()))
            # Bundling is optional, never emit only the partner that was injected.
            if len(pair) == 2 and pivot in pair:
                trial = sum(len(packet(p)) for p in pair)
                if trial <= budget:
                    chosen, cost = [pivot, next(p for p in pair if p != pivot)], trial
    for p in ranked:
        size = len(packet(p))
        if p not in chosen and cost + size <= budget:
            chosen.append(p)
            cost += size
    assert cost == sum(len(packet(p)) for p in chosen) <= budget
    return tuple(p.rid for p in chosen), cost, lookups


def evaluate_reads():
    totals = {}
    groups = {r.group: tuple(p for p in PACK if p.group == r.group) for r in PACK if r.group}
    for seed in SEEDS:
        snapshots = stream(seed, originals=PACK)
        payload = {p.rid: p for p in snapshots}
        db = ranking_store([MemoryRecord(id=p.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime(2026, 12, 16), content=p.body,
                                        metadata={"source": p.source}) for p in snapshots])
        try:
            for stratum, cases in (*QUESTIONS.items(), ("mixed", MIXED), ("mixed-paraphrase", (
                ("g-h", "¿Qué cambió en Path.glob, y adónde van los vínculos a carpetas al recorrerlas sin seguirlos?", {"glob-old", "glob-new", "walk"}),
                ("u-h", "¿Qué sustituye a utcnow y cómo convierto una marca POSIX al huso elegido?", {"utc-old", "utc-new", "timestamp"}),
                ("s-h", "Qué cambió en transacciones sqlite3 y si puedo sacar una copia mientras alguien consulta", {"sql-old", "sql-new", "backup"}),
            ))):
                for _, q, expected in cases:
                    ranked = [payload[m.id] for m in db.search(q, top_k=4, record_access=False)]
                    for budget in BUDGETS:
                        for arm in ("hybrid", "pair", "lexical-guard"):
                            ids, size, lookups = choose(q, ranked, groups, budget, arm)
                            found = set(ids)
                            totals.setdefault((budget, arm, stratum), Counter()).update(
                                recovered=len(found & expected), total=len(expected), complete=expected <= found,
                                queries=1, irrelevant=len(found - expected), bytes=size, lookups=lookups)
            assert all(db.get(r.rid).content == r.body for r in snapshots)
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    for key, row in evaluate_reads().items():
        print(key, dict(row))
