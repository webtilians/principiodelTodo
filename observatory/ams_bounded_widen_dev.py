"""One retry after observed verified replay: stress the public top-3 miss."""
from datetime import datetime
import json

from observatory.ams_equal_budget_dev import _pack
from observatory.ams_evidence_first_dev import CASES
from observatory.ams_rank_replays_dev import ranking_store, shadow_groups
from observatory.ams_shadow_source_replay import Grant
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus

K, CAP, BUDGET = 3, 6, 390
EXTRA = (0, 1, 3, 6, 12)
ARMS = ("fixed-3", "fixed-4", "fixed-6", "retry-6", "shadow-3")
TARGETS = {
    "openstay": ("history", "official-page", "old"),
    "sport": ("sport-date", "adesp-c27-0875", "old"),
    "boe": ("boe-date", "boe-27065", "current"),
}


def capped_candidates(db, query, grants, scope, arm):
    """Return one ranked context at the same unique cap, with explicit work."""
    limits, returned = [], []

    def rank(limit):
        result = db.search(query, top_k=limit, record_access=False)
        limits.append(limit)
        returned.append(len(result))
        eligible = [(r, grants[r.id]) for r in result
                    if r.status == MemoryStatus.ACTIVE and grants[r.id].authorized
                    and grants[r.id].scope == scope]
        groups = shadow_groups(eligible, scope)
        return eligible, [(r, g) for r, g in eligible if r.id in groups]

    first = {"fixed-3": K, "fixed-4": K + 1, "fixed-6": CAP, "retry-6": K, "shadow-3": K}[arm]
    eligible, unique = rank(first)
    trigger = arm == "retry-6" and len(eligible) != len(unique)
    if trigger:
        _, unique = rank(CAP)
    return unique[:K], limits, returned, trigger


def exercise(scope, texts, query, target, repeats, origin_mode):
    originals, grants, labels = {}, {}, {}
    same = next(row for row in texts if row[0] == target)
    origin_of = same[-1]
    fixture = list(texts)
    for idx in range(repeats):
        key = f"copy-{idx:02d}"
        origin = origin_of if origin_mode == "verified" else (
            ("other", f"independent-{idx}", "public") if origin_mode == "independent" else None)
        gold = same[3] if origin_mode == "verified" else {key}
        fixture.append((key, same[1], same[2], gold, origin))
    for key, body, url, criteria, origin in fixture:
        originals[key] = MemoryRecord(id=key, content=body, kind=MemoryKind.EPISODIC,
                                      created_at=datetime(2026, 12, 16), importance=0.5,
                                      metadata={"source": url})
        grants[key], labels[key] = Grant(scope, verified_origin=origin), criteria
    group = shadow_groups([(r, grants[r.id]) for r in originals.values()], scope)
    full = ranking_store(originals.values())
    shadow = ranking_store(originals[key] for key in group)
    try:
        for arm in ARMS:
            records, limits, returned, trigger = capped_candidates(
                shadow if arm == "shadow-3" else full, query, grants, scope, arm)
            ids, used = _pack(records, "hybrid_verified", BUDGET)
            ranked = [r.id for r, _ in records]
            assert len(ranked) <= K and used <= BUDGET and max(limits) <= CAP and len(limits) <= 2
            yield dict(arm=arm, scope=scope, repeats=repeats, origin_mode=origin_mode,
                       ranked=ranked, packet=ids, bytes=used, trigger=trigger, limits=limits,
                       raw_returned=returned, available=sorted({x for key in ranked for x in labels[key]}),
                       emitted=sorted({x for key in ids for x in labels[key]}))
        assert all(full.get(key).content == record.content for key, record in originals.items())
    finally:
        shadow.close()
        full.close()


def evaluate():
    for scope, texts, queries in CASES:
        case, origin_id, needed = TARGETS[scope]
        _, query, _ = next(q for q in queries if q[0] == case)
        for repeats in EXTRA:
            for r in exercise(scope, texts, query, origin_id, repeats, "verified"):
                yield dict(r, found=needed in r["available"], delivered=needed in r["emitted"])
        # Negative controls for identity, with otherwise identical text.
        reference = next(row[1] for row in texts if row[0] == origin_id)
        clean = tuple(row for row in texts if row[1] != reference or row[0] == origin_id)
        for mode in ("independent", "unverified"):
            yield from exercise(scope, clean, query, origin_id, 3, mode)


if __name__ == "__main__":
    print(json.dumps(list(evaluate()), ensure_ascii=False, indent=2))
