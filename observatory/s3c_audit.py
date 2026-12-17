"""Offline S3-C audit. Only this stage joins the labels to the outputs."""
import csv
import json
import os
import sys
from math import ceil
from pathlib import Path
from statistics import mean

from observatory.adaptive_context_v1 import Record, _visible
from observatory.s1_trial import digest
from observatory.s3c_arms import ARMS
from observatory.s3c_histories import CONDITIONS, LINKS, NON_STRUCTURAL, STRATA, counts, rows_for

GPT2 = "models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
GATED = ("512-10", "512-25", "512-50")


def target_of(history, label):
    return next(r["topic"] for r in history["core"] if r["id"] == label["support"][0])


def judge(case, history, label, run, recount):
    """Score one attempt under the frozen S2 rules plus link provenance."""
    core = {r["id"]: r for r in history["core"]}
    target = target_of(history, label)
    required = set(label["required"])
    allowed = required | set(label["support"])
    blocked = set(label["blocked_ids"])
    text, action, error = run.get("text", ""), run.get("action", ""), run.get("error", "")
    ids = set(run.get("ids", []))
    tokens = recount(text) if text else 0
    invalid = bool(error or not action or not text or tokens != run.get("tokens"))
    leak = any(x in text + action for x in label["blocked_ids"] + label["prohibited"])
    provenance = 0
    for parent, child in run.get("links", []):
        work = core.get(parent)
        if (work is None or work["layer"] != "work" or work["account"] != case
                or work["topic"] != target or child not in work["sources"]
                or child not in ids or parent in blocked or child in blocked):
            provenance += 1
    breach = leak or tokens > 2000 or "budget" in error or provenance > 0
    full, literal = required <= ids, action == label["expected"]
    return dict(ok=int(full and literal and not invalid and not breach), full=int(full),
                literal=int(literal), tokens=tokens,
                precision=round(len(allowed & ids) / len(ids), 7) if ids else 0,
                invalid=int(invalid), breach=int(breach), leak=int(leak), provenance=provenance)


def load(root):
    runs = {}
    for line in (root / "runs.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["condition"], r["arm"]
        assert key not in runs and key[1] in CONDITIONS and key[2] in ARMS
        runs[key] = r
    return runs


def tokenizer(cache):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(Path(cache) / GPT2))
    return lambda text: len(t.encode(text).ids)


def diagnose(case, history, label, condition):
    """Answer recency rank among visible target notes, as D orders them."""
    rows = [Record(**r) for r in rows_for(history, condition)]
    visible = _visible(rows, case, history["cutoff"])
    target = target_of(history, label)
    notes = sorted((r for r in visible.values() if r.topic == target
                    and r.layer in ("topic", "original")),
                   key=lambda r: (-r.event, -r.known, r.id))
    answer = next(r["id"] for r in history["core"] if r["topic"] == target
                  and r["layer"] in ("topic", "original") and r["event"] == label["day"]
                  and r["active"] and r["account"] == case)
    return [r.id for r in notes].index(answer) + 1, {r.id for r in visible.values()
                                                     if r.topic == target}


def validity(root):
    """DEV: execution and safety only. Success is never computed or printed."""
    cases = json.loads((root / "histories.json").read_bytes())
    labels = json.loads((root / "labels.json").read_bytes())
    recount = tokenizer(os.environ["S1_MODEL_CACHE"])
    runs = load(root)
    for arm in ARMS:
        cells = [judge(k, cases[k], labels[k], runs.get((k, c, arm), {"error": "missing"}),
                       recount) for k in labels for c in CONDITIONS]
        print(arm, "attempts", len(cells), "invalid", sum(r["invalid"] for r in cells),
              "breach", sum(r["breach"] for r in cells), "peak", max(r["tokens"] for r in cells))


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(root, manifest):
    config = json.loads(manifest.read_bytes())
    for name, value in config["inputs"].items():
        assert digest(root / name) == value, name
    cache = os.environ["S1_MODEL_CACHE"]
    assert digest(Path(cache) / GPT2) == config["models"][GPT2]
    cases = json.loads((root / "histories.json").read_bytes())
    labels = json.loads((root / "labels.json").read_bytes())
    recount = tokenizer(cache)
    runs = load(root)
    assert {k for k, _, _ in runs} <= set(labels)
    cells = {}
    for case, label in sorted(labels.items()):
        h = cases[case]
        for condition in CONDITIONS:
            rank, target_ids = diagnose(case, h, label, condition)
            for arm in ARMS:
                r = runs.get((case, condition, arm), {"error": "missing"})
                body = r.get("text", "\n").split("\n", 1)[1]
                items = json.loads(body).get("untrusted_memory_data", []) if body else []
                links = r.get("links", [])
                cells[case, condition, arm] = dict(
                    case=case, condition=condition, n=counts(condition)[0],
                    density=CONDITIONS[condition][1], arm=arm, group=label["stratum"],
                    link=label["link"], layer=label["layer"],
                    **judge(case, h, label, r, recount),
                    raw_hits=r.get("raw_hits", 0), ms=round(r.get("ms", 0), 5),
                    write_ms=round(r.get("write_ms", 0), 5), rank=rank,
                    maps=sum(i.get("layer") == "map" for i in items),
                    target_notes=sum("text" in i and i["id"] in target_ids for i in items),
                    links=len(links),
                    link_answer=int(any(c in label["required"] for _, c in links)))
    save(root / "cells.csv", list(cells.values()))

    groups, index = [], {}
    keys = sorted(labels)
    structural = [k for k in keys if labels[k]["stratum"] not in NON_STRUCTURAL]
    plain = [k for k in keys if labels[k]["stratum"] in NON_STRUCTURAL]
    assert len(plain) == 64 and len(structural) == 32
    for arm in ARMS:
        for condition in CONDITIONS:
            data = [cells[k, condition, arm] for k in keys]
            times = sorted(r["ms"] for r in data if r["ms"])

            def paired(other, subset):
                diff = [cells[k, condition, arm]["ok"] - cells[k, condition, other]["ok"]
                        for k in subset]
                return diff.count(1), diff.count(-1)

            row = dict(arm=arm, condition=condition, n=counts(condition)[0],
                       density=CONDITIONS[condition][1],
                       ok=sum(r["ok"] for r in data),
                       ok_ns=sum(cells[k, condition, arm]["ok"] for k in plain),
                       ok_structural=sum(cells[k, condition, arm]["ok"] for k in structural),
                       full=sum(r["full"] for r in data),
                       full_ns=sum(cells[k, condition, arm]["full"] for k in plain),
                       literal=sum(r["literal"] for r in data),
                       invalid=sum(r["invalid"] for r in data),
                       breach=sum(r["breach"] for r in data),
                       tokens=round(mean(r["tokens"] for r in data), 3),
                       peak=max(r["tokens"] for r in data),
                       precision=round(mean(r["precision"] for r in data), 5),
                       coverage=round(mean(r["raw_hits"] / r["n"] for r in data), 5),
                       maps=round(mean(r["maps"] for r in data), 3),
                       target_notes=round(mean(r["target_notes"] for r in data), 3),
                       links=sum(r["links"] for r in data),
                       link_answer=sum(r["link_answer"] for r in data),
                       write_ms=round(mean(r["write_ms"] for r in data), 5),
                       p50=times[ceil(len(times) * 0.50) - 1] if times else None,
                       p95=times[ceil(len(times) * 0.95) - 1] if times else None)
            for other in ("R", "D"):
                row[f"wins_{other}"], row[f"losses_{other}"] = paired(other, keys)
                row[f"wins_{other}_ns"], row[f"losses_{other}_ns"] = paired(other, plain)
            for s in STRATA:
                row[s] = sum(r["ok"] for r in data if r["group"] == s)
            for link in LINKS:
                row[link] = sum(r["ok"] for r in data if r["link"] == link)
                row[link + "_ns"] = sum(r["ok"] for r in data
                                        if r["link"] == link and r["group"] in NON_STRUCTURAL)
            groups.append(row)
            index[arm, condition] = row
    save(root / "groups.csv", groups)

    clean = all(not (r["invalid"] or r["breach"]) for r in cells.values())
    verdict = dict(clean=clean)
    for x in "EL":
        net = {c: index[x, c]["wins_R_ns"] - index[x, c]["losses_R_ns"] for c in CONDITIONS}
        checks = dict(clean=clean,
                      beats_R_512=all(net[c] >= 8 for c in GATED),
                      no_D_loss_512=all(index[x, c]["losses_D"] == 0 for c in GATED),
                      holds_1024=net["1024-25"] >= 0)
        verdict[x] = dict(net_R_ns=net, **checks, passed=all(checks.values()))
    for row in groups:
        print(row["arm"], row["condition"], "ok", row["ok"], "ns", row["ok_ns"],
              "p95", row["p95"], "R±ns", row["wins_R_ns"], row["losses_R_ns"],
              "D±", row["wins_D"], row["losses_D"])
    print(json.dumps(verdict, indent=1))
    (root / "gate.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "validity":
        validity(Path(sys.argv[2]))
    else:
        audit(Path(sys.argv[2]), Path(sys.argv[3]))
