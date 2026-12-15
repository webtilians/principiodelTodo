#!/usr/bin/env python3
"""B100 matched four-instance DEV baseline comparator; no model calls."""
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED = {"profile-0031:inst0", "profile-0023:inst0",
            "profile-0047:inst0", "profile-0045:inst0"}
MANIFEST = "ee72519f6160c223f185e2d5229c8aa5dbdfd715ede077ae20aabe015fbfff26"
SETTINGS = dict(split="dev", mode="real", bemula_commit="862aff6be384",
                instances=4, items=280, reader="gpt-5.6-luna",
                judge="deepseek-flash", planner="llm",
                embeddings="text-embedding-3-small", top_k=16,
                context_budget=3000, prune=False, forget_candidates="all")
REFS = {"historical": "92eef8e", "current": "6a4f3aa"}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read_run(path, ref):
    meta = json.loads((path / "run_meta.json").read_text())
    metrics = json.loads((path / "metrics.json").read_text())
    rows = [json.loads(s) for s in (path / "items.jsonl").read_text().splitlines() if s.strip()]
    require(meta["commit"] == ref, f"wrong product commit: {meta['commit']}")
    for k, v in SETTINGS.items():
        require(meta.get(k) == v, f"unmatched setting: {k}: {meta.get(k)!r}")
    keys = sorted((r["instance_id"], r["item_id"], r["variant"]) for r in rows)
    require(len(keys) == len(set(keys)) == 280, "missing or duplicate records")
    require({k[0] for k in keys} == EXPECTED, "unexpected instance set")
    digest = hashlib.sha256(json.dumps(keys, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    require(digest == MANIFEST, "historical DEV manifest mismatch")
    verdicts = {k: v["strict_pass"] for k, v in metrics["by_request"].items()}
    require(len(verdicts) == 14 and all(type(v) is bool for v in verdicts.values()), "invalid request verdicts")
    require(abs(sum(verdicts.values()) / 14 - metrics["request_pass_rate"]) < 1e-12, "RPR mismatch")
    headline = {k: metrics[k] for k in ("RA", "FE", "PR", "RLA", "bemula_score", "request_pass_rate")}
    headline["AR"] = metrics["AR"]["average"]
    return meta, headline, verdicts

def compare(historical, current):
    a, ma, va = read_run(historical, REFS["historical"])
    b, mb, vb = read_run(current, REFS["current"])
    require(set(va) == set(vb), "request manifests differ")
    delta = {k: mb[k] - ma[k] for k in ma}
    transitions = {"improved": sum(not va[k] and vb[k] for k in va),
                   "regressed": sum(va[k] and not vb[k] for k in va),
                   "still_pass": sum(va[k] and vb[k] for k in va),
                   "still_fail": sum(not va[k] and not vb[k] for k in va)}
    settings_match = a.get("agent_temperature") == b.get("agent_temperature")
    clean = a.get("judge_failures") == b.get("judge_failures") == 0
    return {"scope": "paired historical four DEV instances; not Lite or independent confirmation",
            "manifest_sha256": MANIFEST, "historical": ma, "current": mb,
            "delta": delta, "strict_requests": {"historical": sum(va.values()), "current": sum(vb.values()), "total": 14},
            "transitions": transitions, "historical_meta": a, "current_meta": b,
            "temperature_match": settings_match, "zero_judge_failures": clean,
            "descriptive_G2_threshold": delta["request_pass_rate"] > 0 and delta["bemula_score"] > 0 and all(delta[k] >= -0.02 for k in ("RA","PR","RLA")),
            "warning": "Provider versions and usage may be unreported; four instances are diagnostic only. Judge failures are retained, not relabeled. No causal attribution to individual memory modules."}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical", type=Path)
    p.add_argument("current", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.historical, args.current)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
