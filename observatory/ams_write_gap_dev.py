"""Write-selection stress test under a frozen wire cap, never called in production."""
from collections import Counter
import json

from observatory import ams_delayed_write_budget_dev as origin
from observatory import ams_python_write_transfer_dev as python


def originals_once(rows):
    seen = set()
    for p in rows:
        key = (p.event, p.source, p.body)
        if key not in seen:
            seen.add(key)
            yield p


def pack(batch, cap, arm):
    if arm == "save-all":
        return batch
    recent = tuple(reversed(batch))
    sizes = [len(p.wire) for p in recent]
    if arm in {"fifo", "recent-fit"}:
        picked = []
        for p, size in zip(recent, sizes, strict=True):
            if size > cap:
                if arm == "fifo":
                    break
            else:
                cap -= size
                picked.append(p)
        return tuple(reversed(picked))
    if arm != "count-opt":
        raise ValueError(arm)
    # Exact knapsack on serialized byte lengths. The newest note has highest bit.
    states = {0: (0, 0)}
    n = len(recent)
    for i, size in enumerate(sizes):
        bit = 1 << (n - 1 - i)
        for cost, (count, mask) in list(states.items()):
            if cost + size <= cap:
                val = (count + 1, mask | bit)
                states[cost + size] = max(val, states.get(cost + size, (0, 0)))
    _, mask = max(states.values())
    return tuple(reversed([p for i, p in enumerate(recent) if mask & (1 << (n - 1 - i))]))


def evaluate():
    results = {}
    for name, packets, questions, gold in (
        ("strava-apple", origin.ORIGINALS, origin.QUERIES, origin.GOLD),
        ("python-3.12", python.PACKETS, python.QUESTIONS, python.GOLD),
    ):
        for replay in (False, True):
            for pct in origin.FRACTIONS:
                cap = sum(len(p.wire) for p in packets) * pct // 100
                key = f"{name}:{pct}:{int(replay)}"
                out = results[key] = {a: Counter() for a in ("fifo", "recent-fit", "count-opt", "save-all")}
                for seed in origin.SEEDS:
                    batch = tuple(originals_once(origin.stream(seed, replay, packets)))
                    expected = tuple(origin.stream(seed, False, packets))
                    assert batch == expected
                    prior = {gold[p.event] for p in pack(batch, cap, "fifo")}
                    for arm, scores in out.items():
                        kept = pack(batch, cap, arm)
                        used = sum(len(p.wire) for p in kept)
                        assert arm == "save-all" or used <= cap
                        present = {gold[p.event] for p in kept}
                        scores.update(origin.score(kept, questions, gold))
                        scores.update(bytes=used, events=len(kept),
                                      target_gain=sum(len(g & (present - prior)) for _, _, g in questions),
                                      target_loss=sum(len(g & (prior - present)) for _, _, g in questions))
    accepted = {a: all(c[a]["recovered"] > c["fifo"]["recovered"] and not c[a]["target_loss"]
                       for k, c in results.items() if k.endswith(":0"))
                for a in ("recent-fit", "count-opt")}
    return {"results": results, "accepted": accepted}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
