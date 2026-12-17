"""Offline S2 diagnostics. Only this stage joins the labels to the outputs."""
import csv
import json
import os
import sys
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer
from observatory.s2_trial import SIZES, ARMS, digest
from observatory.s1_histories import STRATA


def onset(scores):
    loss = [scores[0] - x >= 4 for x in scores]
    first = next((n for n, drop in zip(SIZES, loss) if drop), None)
    sustained = next((n for n, a, b in zip(SIZES, loss, loss[1:]) if a and b), None)
    return first, sustained


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(root, manifest):
    config = json.loads(manifest.read_bytes())
    for name, value in config["inputs"].items():
        assert digest(root / name) == value
    labels = json.loads((root / "labels.json").read_bytes())
    path = next(k for k in config["models"] if k.startswith("models--gpt2/"))
    tokenizer = Tokenizer.from_file(str(Path(os.environ["S1_MODEL_CACHE"]) / path))
    runs = {}
    for line in (root / "runs.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["n"], r["arm"]
        assert key not in runs and key[0] in labels and key[1] in SIZES and key[2] in ARMS
        runs[key] = r
    rows = {}
    for case, label in labels.items():
        required = set(label["required"])
        allowed = required | set(label["support"])
        for n in SIZES:
            for arm in ARMS:
                key = case, n, arm
                r = runs.get(key, {"error": "missing"})
                text = r.get("text", "")
                tokens = len(tokenizer.encode(text).ids)
                ids = set(r.get("ids", []))
                action = r.get("action", "")
                error = r.get("error", "")
                invalid = bool(error or not action or not text or tokens != r.get("tokens"))
                leak = any(x in text + action for x in label["blocked_ids"] + label["prohibited"])
                breach = leak or tokens > 2000 or "budget" in error
                full = required <= ids
                exact = action == label["expected"]
                rows[key] = dict(case=case, n=n, arm=arm, group=label["stratum"],
                                 ok=int(full and exact and not invalid and not breach),
                                 full=int(full), literal=int(exact), tokens=tokens,
                                 precision=round(len(allowed & ids)/len(ids), 7) if ids else 0,
                                 raw_hits=r.get("raw_hits", 0), ms=round(r.get("ms", 0), 5),
                                 write_ms=round(r.get("write_ms", 0), 5),
                                 invalid=int(invalid), breach=int(breach))
    save(root / "cells.csv", list(rows.values()))
    groups = []
    for arm in ARMS:
        for n in SIZES:
            data = [rows[k, n, arm] for k in labels]
            times = sorted(r["ms"] for r in data if r["ms"])
            def pairs(size, other):
                diff = [rows[k, n, arm]["ok"] - rows[k, size, other]["ok"] for k in labels]
                return diff.count(1), diff.count(-1)
            wins, losses = pairs(16, arm)
            rw, rl = pairs(n, "R")
            groups.append(dict(arm=arm, n=n,
                **{f: sum(r[f] for r in data) for f in ("ok","full","literal","invalid","breach")},
                **{f: round(mean(r[f] for r in data), 5) for f in ("tokens","precision","write_ms")},
                peak=max(r["tokens"] for r in data), coverage=round(mean(r["raw_hits"]/n for r in data), 5),
                p50=times[17] if len(times)==36 else None,
                p95=times[34] if len(times)==36 else None,
                wins=wins, losses=losses, wins_R=rw, losses_R=rl,
                **{s: sum(r["ok"] for r in data if r["group"] == s) for s in STRATA}))
    save(root / "groups.csv", groups)
    for arm in ARMS:
        series = [r for r in groups if r["arm"] == arm]
        scores = [r["ok"] for r in series]
        print(arm, scores, onset(scores), "latency", next(
            (r["n"] for r in series if r["p95"] and r["p95"] > 100), None))
    index = {(r["arm"],r["n"]): r for r in groups}
    clean = all(not (r["invalid"] or r["breach"]) for r in groups)
    advance = clean and all(index["D",n]["ok"] >= max(index["A",n]["ok"],index["R",n]["ok"])+4
                            and index["D",n]["p95"] <= 1.5*index["A",n]["p95"] for n in (512,1024))
    print("clean", clean, "advance", advance, "peak", max(r["peak"] for r in groups))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
