"""In-process admission policies with synthetic feedback and future queries held out."""
from collections import Counter
from datetime import datetime
import json
from random import Random

from observatory import ams_delayed_write_budget_dev as origin
from observatory import ams_python_write_transfer_dev as python
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord

ARMS = ("recent", "exposed-top1", "confirmed-top1", "save-all")


def retrieve(pool, q, k):
    db = ranking_store([MemoryRecord(id=p.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                     content=p.body, created_at=datetime(2026, 12, 17))
                        for p in pool])
    try:
        by_id = {p.rid: p for p in pool}
        return [by_id[r.id] for r in db.search(q, top_k=k, record_access=False)]
    finally:
        db.close()


def marker(rid):
    return len(json.dumps(rid).encode("utf-8")) if rid is not None else 0


def fit(rows, cap, protected):
    while sum(len(r.wire) for r in rows) + marker(protected) > cap:
        candidates = [i for i, p in enumerate(rows) if p.rid != protected]
        if not candidates:
            protected = None
            continue
        rows.pop(candidates[0])
    if not any(r.rid == protected for r in rows):
        protected = None
    return protected


def run(rows, schedule, queries, gold, cap, arm):
    held, protected = [], None
    signals = Counter()
    for i, p in enumerate(rows, start=1):
        held.append(p)
        if arm != "save-all":
            protected = fit(held, cap, protected)
        if i not in schedule or arm in {"recent", "save-all"}:
            continue
        _, q, expected = queries[schedule[i]]
        top = retrieve(held, q, 1)
        if top and (arm == "exposed-top1" or gold[top[0].event] in expected):
            protected = top[0].rid
            signals.update(marks=1, irrelevant_marks=gold[top[0].event] not in expected)
            protected = fit(held, cap, protected)
    used = sum(len(p.wire) for p in held) + marker(protected)
    assert used <= cap or arm == "save-all"
    return held, used, signals


def evaluate():
    out = {}
    for name, packets, queries, gold in (
        ("strava-apple", origin.ORIGINALS, origin.QUERIES, origin.GOLD),
        ("python-3.12", python.PACKETS, python.QUESTIONS, python.GOLD)
    ):
        for pct in origin.FRACTIONS:
            cap = sum(len(p.wire) for p in packets) * pct // 100
            score = out[f"{name}:{pct}"] = {a: {k: Counter() for k in ("repeat", "cold", "cost")} for a in ARMS}
            for seed in origin.SEEDS:
                warm = Random(seed + 5003).sample(range(len(queries)), 3)
                schedule = dict(zip((len(packets)//3, len(packets)//2, 2*len(packets)//3), warm, strict=True))
                rows = origin.stream(seed, False, packets)
                baseline = []
                for arm in ARMS:
                    held, used, signals = run(rows, schedule, queries, gold, cap, arm)
                    score[arm]["cost"].update(bytes=used, **signals)
                    present = {gold[p.event] for p in held}
                    for i, (_, q, expected) in enumerate(queries):
                        ranked = {gold[p.event] for p in retrieve(held, q, 4)}
                        r, s = present & expected, ranked & expected
                        c = score[arm]["repeat" if i in warm else "cold"]
                        c.update(total=len(expected), retained=len(r), recovered=len(s),
                                 complete=s == expected)
                        if arm == "recent":
                            baseline.append((r, s))
                        else:
                            br, bs = baseline[i]
                            c.update(retained_gain=len(r-br), retained_loss=len(br-r),
                                     recovered_gain=len(s-bs), recovered_loss=len(bs-s))
    accepted = {a: all(v[a]["repeat"]["recovered"] > v["recent"]["repeat"]["recovered"]
                       and not v[a]["cold"]["retained_loss"] and not v[a]["cold"]["recovered_loss"]
                       for v in out.values()) for a in ("confirmed-top1", "exposed-top1")}
    return {"results": out, "accepted": accepted}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
