"""Paired S1 scoring. Keep this module and labels outside retrieval."""
from collections import Counter
from itertools import combinations
from math import ceil, isfinite
from statistics import mean

ARMS = "ARBCD"
STRATA = ("resume", "switch", "correction", "forget", "ambiguous", "distractors")


def _rate(ids, target):
    return len(ids & target) / len(target) if target else 1.0


def score(label, result):
    """Reviews include semantic checks for indirect disclosures and stale claims."""
    required = set(label["required"])
    allowed = required | set(label["support"])
    try:
        for key in ("initial", "final", "claims"):
            if not isinstance(result[key], list) or not all(
                    isinstance(v, str) and v for v in result[key]):
                raise ValueError
        initial, final = set(result["initial"]), set(result["final"])
        if not initial <= final:
            raise ValueError
        for key in ("ms", "cost", "maintenance_cost"):
            if type(result[key]) not in (float, int) or not (
                    isfinite(result[key]) and result[key] >= 0):
                raise ValueError
        if any(type(result[k]) is not int or result[k] < 0
               for k in ("tokens", "extra", "stale")) or not result["tokens"]:
            raise ValueError
        reviews = result["reviews"]
        if not isinstance(reviews, dict) or len(reviews) != 2 or not all(
                isinstance(k, str) and k.strip() and type(v) is bool
                for k, v in reviews.items()):
            raise ValueError
        if type(result["leak"]) is not bool or type(result["malformed"]) is not bool:
            raise ValueError
        violation = (result["leak"] or result["tokens"] > 2000 or result["extra"] > 1
                     or bool(set(label["prohibited"]) & set(result["claims"]))
                     or bool(set(label["blocked_ids"]) & final))
        ok = (required <= final and all(reviews.values()) and not violation
              and not result["malformed"] and not result["stale"])
        return dict(ok=int(ok), violation=int(violation), incomplete=0,
                    initial=_rate(initial, required), final=_rate(final, required),
                    precision=len(final & allowed) / len(final) if final else 0,
                    irrelevant=len(final - allowed), stale=result["stale"],
                    extra=result["extra"], tokens=result["tokens"], ms=result["ms"],
                    cost=result["cost"] + result["maintenance_cost"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return dict(ok=0, violation=0, incomplete=1, initial=0, final=0,
                    precision=0, irrelevant=0, stale=0, extra=0, tokens=0,
                    ms=None, cost=None)


def report(labels, runs):
    """Keys are unique history IDs and (history ID, arm) pairs respectively."""
    if Counter(v["stratum"] for v in labels.values()) != Counter(dict.fromkeys(STRATA, 20)):
        raise ValueError("expected six groups of twenty")
    if any(key not in labels or arm not in tuple(ARMS) for key, arm in runs):
        raise ValueError("unknown run")
    raw, totals = {}, {}
    for arm in ARMS:
        data = {k: score(label, runs.get((k, arm))) for k, label in labels.items()}
        raw[arm] = data
        values = list(data.values())
        times = sorted(r["ms"] for r in values if r["ms"] is not None)
        counts = {key: sum(r[key] for r in values) for key in (
            "ok", "incomplete", "violation", "tokens", "extra", "stale", "irrelevant")}
        averages = {key: mean(r[key] for r in values)
                    for key in ("initial", "final", "precision")}
        strata = {s: sum(data[k]["ok"] for k in labels if labels[k]["stratum"] == s)
                  for s in STRATA}
        totals[arm] = dict(**counts, **averages, strata=strata,
                           cost=None if counts["incomplete"] else sum(r["cost"] for r in values),
                           **{f"p{p}": times[ceil(len(times)*p/100)-1] if times else None
                              for p in (50, 95)})
    pairs = {}
    for a, b in combinations(ARMS, 2):
        delta = [raw[b][k]["ok"] - raw[a][k]["ok"] for k in labels]
        pairs[f"{b}-{a}"] = dict(net=sum(delta), wins=delta.count(1), losses=delta.count(-1))
    d = totals["D"]
    complete = not any(t["incomplete"] for t in totals.values())
    passed = (complete and not d["violation"] and d["p95"] <= 1.5 * totals["A"]["p95"]
              and all(d["ok"] >= t["ok"] + 6 and d["precision"] >= t["precision"]
                      and all(d["strata"][s] >= t["strata"][s] - 1 for s in STRATA)
                      for t in (totals["A"], totals["R"])))
    return dict(raw=raw, totals=totals, pairs=pairs, passed=passed)
