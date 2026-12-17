"""Use feedback only within a read shortlist+byte cap; all originals remain."""
from collections import Counter
import json
from random import Random

from observatory import ams_delayed_write_budget_dev as origin
from observatory import ams_python_write_transfer_dev as python
from observatory.ams_feedback_write_dev import retrieve

ARMS = ("greedy", "any-marked", "same-question")


def pack(pool, cap, hint=None):
    if hint is not None and any(p.rid == hint for p in pool):
        pool = sorted(pool, key=lambda p: p.rid != hint)
    selected = []
    for p in pool:
        n = len(p.wire)
        if n <= cap:
            selected.append(p)
            cap -= n
    return selected


def evaluate():
    out = {}
    for name, packets, questions, gold in (
        ("strava-apple", origin.ORIGINALS, origin.QUERIES, origin.GOLD),
        ("python-3.12", python.PACKETS, python.QUESTIONS, python.GOLD)
    ):
        for cap in (355, 525):
            results = out[f"{name}:{cap}"] = {a: {k: Counter() for k in ("repeat", "cold")} for a in ARMS}
            for seed in origin.SEEDS:
                rows = tuple(origin.stream(seed, False, packets))
                warm = Random(seed + 5003).sample(range(len(questions)), 3)
                confirmed = {}
                for cutoff, i in zip((len(rows)//3, len(rows)//2, 2*len(rows)//3), warm, strict=True):
                    _, q, expected = questions[i]
                    candidate = retrieve(rows[:cutoff], q, 1)
                    if candidate and gold[candidate[0].event] in expected:
                        confirmed[q] = candidate[0].rid
                last = next(reversed(confirmed.values()), None)
                for i, (_, q, expected) in enumerate(questions):
                    pool = retrieve(rows, q, 8)
                    control = pack(pool, cap)
                    baseline = {gold[p.event] for p in control} & expected
                    for a, mark in zip(ARMS, (None, last, confirmed.get(q)), strict=True):
                        sent = pack(pool, cap, mark)
                        used = sum(len(p.wire) for p in sent)
                        assert used <= cap and all(p in pool for p in sent)
                        relevant = {gold[p.event] for p in sent} & expected
                        results[a]["repeat" if i in warm else "cold"].update(
                            n=len(expected), recovered=len(relevant), complete=relevant == expected,
                            bytes=used, changed=sent != control,
                            gain=len(relevant-baseline), loss=len(baseline-relevant))
                assert set(rows) == set(packets) and len(rows) == len(packets)
    accepted = {a: all(v[a]["repeat"]["gain"] > 0 and not v[a]["repeat"]["loss"]
                       and not v[a]["cold"]["loss"] for v in out.values()) for a in ARMS[1:]}
    return {"results": out,"accepted": accepted}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
