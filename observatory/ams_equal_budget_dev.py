"""Frozen synthetic comparison of evidence selection from the same hybrid pool.

Run: PYTHONPATH=src:. python -m observatory.ams_equal_budget_dev
Counts are citation/evidence coverage, not model-answer accuracy or savings
at admission. All variants keep the same prebuilt store.
"""
from collections import defaultdict
from datetime import datetime, timedelta
import json

from observatory.ams_shadow_source_replay import Grant
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus


DOMAINS = (
    "agenda del taller", "entrega de material", "préstamo de sala", "turno de soporte",
    "reserva de vehículo", "revisión de planos", "ensayo del equipo", "visita de obra",
)
SCENARIOS = ("replayed", "independent", "crowded", "plain", "revision", "other_scope")
ARMS = ("chronological", "hybrid", "hybrid_text", "hybrid_verified", "hybrid_group_ids")
BUDGETS = (125, 225, 390)
TOP_K = 10
SCOPE = "fixture-es"


def _group_ids(candidates, budget):
    """Reuse identical text in the packet, keeping every emitted source ID."""
    entries, by_body = [], {}

    def encoded(item):
        return json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"

    sizes, used = [], 0
    for row, _ in candidates:
        index = by_body.get(row.content)
        if index is None:
            proposal = {"id": row.id, "text": row.content}
            rendered_size = len(encoded(proposal))
            if used + rendered_size <= budget:
                by_body[row.content] = len(entries)
                entries.append(proposal)
                sizes.append(rendered_size)
                used += rendered_size
        else:
            old = entries[index]
            ids = old["ids"] if "ids" in old else [old["id"]]
            proposal = {"ids": [*ids, row.id], "text": row.content}
            rendered_size = len(encoded(proposal))
            if used + rendered_size - sizes[index] <= budget:
                used += rendered_size - sizes[index]
                entries[index], sizes[index] = proposal, rendered_size
    packet = b"".join(map(encoded, entries))
    assert len(packet) == used
    ids = [rid for item in map(json.loads, packet.splitlines())
           for rid in (item["ids"] if "ids" in item else [item["id"]])]
    return ids, used


def _pack(candidates, arm, budget):
    if arm == "hybrid_group_ids":
        return _group_ids(candidates, budget)
    if arm == "chronological":
        candidates = sorted(candidates, key=lambda x: (x[0].created_at, x[0].id), reverse=True)
    seen, lines = set(), []
    used = 0
    for row, grant in candidates:
        fingerprint = None
        if arm == "hybrid_text":
            fingerprint = row.content
        elif arm == "hybrid_verified" and grant.verified_origin and all(grant.verified_origin):
            fingerprint = (grant.scope, grant.verified_origin, row.content)
        if fingerprint is not None and fingerprint in seen:
            continue
        envelope = json.dumps({"id": row.id, "text": row.content}, ensure_ascii=False,
                              separators=(",", ":")).encode() + b"\n"
        if used + len(envelope) > budget:
            continue
        if fingerprint is not None:
            seen.add(fingerprint)
        lines.append(row.id)
        used += len(envelope)
    return lines, used


def _case(db, domain, scenario, serial):
    clock = datetime(2026, 8, 3)
    grants, criterion = {}, {}

    def add(key, body, age, importance, *, label=None, origin=None, scope=SCOPE, allow=True):
        rid = f"doc-{serial:02d}-{key}"
        db.add(MemoryRecord(id=rid, content=body, kind=MemoryKind.EPISODIC,
                            importance=importance, created_at=clock + timedelta(minutes=age)),
               alone=True)
        grants[rid] = Grant(scope, allow, origin)
        if label:
            criterion[rid] = label

    key = ("sender-a", "entry-1", "r1")
    body = f"{domain.capitalize()}: convocatoria vigente para el martes a las nueve."
    correction = f"Confirmado para {domain}: sustituye martes por jueves a las doce."
    for j in range(3):
        add(f"aside-{j}", f"{domain.capitalize()}: ya se recibió el aviso.", 100 + j, 0.1)
    if scenario == "replayed" or scenario == "crowded":
        for j in range(4 if scenario == "replayed" else 10):
            add(f"copy-{j:02d}", body, 10 + j, 0.97, label="notice", origin=key)
        add("detail", correction, 8, 0.1, label="correction")
    elif scenario == "independent":
        add("one", body, 7, 0.99, label="source-a", origin=key)
        add("two", body, 6, 0.98, label="source-b", origin=("sender-b", "entry-2", "r1"))
    else:
        add("one", body, 7, 0.99, label="notice", origin=key)
        add("detail", correction, 6, 0.75, label="correction",
            origin=("sender-a", "entry-1", "r2") if scenario == "revision" else None)
        if scenario == "other_scope":
            add("denied", body, 120, 1.0, scope="other-scope", allow=False, origin=key)
    return grants, criterion


def evaluate():
    stats = defaultdict(lambda: {"hits": 0, "required": 0, "complete": 0, "queries": 0,
                                 "bytes": 0, "irrelevant": 0, "repeat_evidence": 0})
    for serial, (domain, scenario) in enumerate(
        (d, s) for d in DOMAINS for s in SCENARIOS
    ):
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            grants, criterion = _case(db, domain, scenario, serial)
            before = len(db.all())
            expected = set(criterion.values())
            fetched = db.search(domain, top_k=TOP_K, record_access=False)
            candidates = [(row, grants[row.id]) for row in fetched
                          if grants[row.id].scope == SCOPE and grants[row.id].authorized
                          and row.status == MemoryStatus.ACTIVE]
            available = {r.id for r, _ in candidates}
            for budget in BUDGETS:
                for arm in ARMS:
                    ids, used = _pack(candidates, arm, budget)
                    assert used <= budget and set(ids) <= available
                    labels = [criterion[rid] for rid in ids if rid in criterion]
                    for stratum in (scenario, "all"):
                        s = stats[(stratum, budget, arm)]
                        s["queries"] += 1
                        s["hits"] += len(set(labels))
                        s["required"] += len(expected)
                        s["complete"] += set(labels) == expected
                        s["bytes"] += used
                        s["irrelevant"] += len(ids) - len(labels)
                        s["repeat_evidence"] += len(labels) - len(set(labels))
            assert len(db.all()) == before
        finally:
            db.close()
    return [{"case": case, "budget": budget, "arm": arm, **stat}
            for (case, budget, arm), stat in sorted(stats.items())]


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
