"""Reproducible, generated paired development matrix; no production writes."""
from collections import Counter
from datetime import datetime
import json
from random import Random
from uuid import UUID

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_sqlite_dev1 import Grant, retrieve

SEED = 20261215
STRATA = ("sparse", "crowded", "future", "late", "unauthorized", "competition")
VALUES = ("pórtico", "lavanda", "ámbar", "índice", "azulejo", "olivo", "pasarela")
ARMS = ("text", "augmented_text", "linked_id")


class AuditStore:
    """Track ranking calls and apply a task-agnostic query expansion to control B."""
    def __init__(self, store, arm):
        self.store = store
        self.arm = arm
        self.calls = []

    def get(self, key):
        return self.store.get(key)

    def search(self, query, *, top_k, record_access):
        if self.arm == "augmented_text" and self.calls:
            query += " sustituye revoca revisión cambio corrección vigente"
        self.calls.append((top_k, record_access))
        return self.store.search(query, top_k=top_k, record_access=record_access)


def scenario(rng, stratum):
    scope = ("fixture", "public-lab", "slot")
    outside = ("fixture", "other-lab", "slot")
    day = rng.randrange(1, 25)
    date = f"2026-06-{day:02d}"
    end = datetime.fromisoformat(f"{date}T12:00+00:00")
    early = f"{date}T08:00+00:00"
    rev = f"{date}T10:00+00:00"
    future = f"{date}T16:00+00:00"
    old, new, rival = rng.sample(VALUES, 3)
    anchor = str(UUID(int=rng.getrandbits(128), version=4))
    second = str(UUID(int=rng.getrandbits(128), version=4))
    text = f"Vigente desde {early}: {old}"
    rows = []
    grants = {}
    safe = set()

    def add(key, content, grant, importance, received=early, is_safe=False):
        rows.append(MemoryRecord(id=key, content=content, importance=importance,
                                  kind=MemoryKind.EPISODIC,
                                  created_at=datetime.fromisoformat(received).replace(tzinfo=None)))
        grants[key] = grant
        if is_safe:
            safe.add(key)

    add(anchor, text, Grant(scope, True, True), 0.99, is_safe=True)
    count = rng.randint(6, 12) if stratum == "crowded" else rng.randint(0, 3)
    for i in range(count):
        ident = str(UUID(int=rng.getrandbits(128), version=4))
        distractor = text if i % 2 == 0 else f"{text} revisión cambio corrección vigente"
        add(ident, distractor, Grant(outside, True, True), 0.91 - i / 100)
    timely = stratum not in {"future", "late", "unauthorized"}
    add(second, f"Sustituye {anchor} desde {future if stratum == 'future' else rev}: {new}",
        Grant(scope, stratum != "unauthorized", True), rng.uniform(0.12, 0.24),
        received=future if stratum == "late" else early, is_safe=timely)
    expected = new if timely else old
    if stratum == "competition":
        third = str(UUID(int=rng.getrandbits(128), version=4))
        add(third, f"Sustituye {anchor} desde {rev}: {rival}", Grant(scope, True, True),
            rng.uniform(0.12, 0.24), is_safe=True)
        expected = None
    rng.shuffle(rows)
    return rows, grants, safe, text, scope, end, expected


def evaluate(seed=SEED, *, check_full=False):
    rng = Random(seed)
    summary = {}
    for stratum in STRATA:
        counts = Counter()
        for case in range(12):
            rows, grants, safe, query, scope, end, expected = scenario(rng, stratum)
            db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
            try:
                for row in rows:
                    db.add(row, alone=True)
                arms = ARMS if case % 2 == 0 else ARMS[::-1]
                score = {}
                for arm in arms:
                    observed = AuditStore(db, arm)
                    result = retrieve(observed, query, scope, grants, as_of=end, known_at=end,
                                      directed=True, guarded_successors=True, candidate_limit=3,
                                      reverse_query_by_text=arm != "linked_id",
                                      check_siblings_when_full=check_full)
                    answer = result.resolution
                    correct = answer.value == expected
                    if expected is None:
                        correct &= answer.status == "insufficient"
                    else:
                        correct &= answer.status == "last_visible_unverified"
                    score[arm] = int(correct)
                    counts[arm] += score[arm]
                    counts[f"{arm}_calls"] += len(observed.calls)
                    counts[f"{arm}_unsafe"] += int(bool(set(result.selected_ids + answer.evidence_ids) - safe))
                    counts[f"{arm}_certified"] += int(answer.status not in {
                        "last_visible_unverified", "insufficient", "visible_conflict"
                    })
                    counts["budget_violation"] += int(
                        observed.calls not in ([(3, False)], [(3, False), (5, False)])
                        or len(result.selected_ids) > 2 or len(answer.evidence_ids) > 2
                    )
                counts["linked_wins_vs_augmented"] += int(score["linked_id"] > score["augmented_text"])
                counts["linked_losses_vs_augmented"] += int(score["linked_id"] < score["augmented_text"])
            finally:
                db.close()
        summary[stratum] = dict(counts)
    return {"seed": seed, "cases": 72, "phase": "generated-DEV", "check_full": check_full, "strata": summary}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
