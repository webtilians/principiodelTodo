"""Offline S5 audit. Only this stage joins the labels to the outputs.

S, P plus status records, is derived exactly: P's cell on resolved snapshots, H's
on unresolved ones (H without links equals P when a project is resolved).
"""
import csv
import json
import os
import sys
from math import ceil
from pathlib import Path
from statistics import mean

from observatory.adaptive_context_v1 import Record, _visible, _words
from observatory.s1_trial import digest
from observatory.s5_arms import ARMS, raw_records, resolve
from observatory.s5_histories import (CONDITIONS, LEVELS, LINKS, NON_STRUCTURAL, OVERRIDES,
                                      STRATA, rows_for)
from observatory.s5_trial import load

GPT2 = "models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
GATED = ("512-10", "512-25", "512-50")
CONTINUITY = ("resume", "ambiguous")
ALL_ARMS = ARMS + "S"
POOLED_MARGIN = 36
CONTINUITY_MARGIN = 12
P95_LIMIT = 150.0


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


def tokenizer(cache):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(Path(cache) / GPT2))
    return lambda text: len(t.encode(text).ids)


def diagnose(case, history, label, condition):
    """Answer rank by recency and in D's topic order; resolution; target and status IDs."""
    rows = [Record(**r) for r in rows_for(history, condition)]
    visible = _visible(rows, case, history["cutoff"])
    target = target_of(history, label)
    notes = sorted((r for r in visible.values() if r.topic == target
                    and r.layer in ("topic", "original")),
                   key=lambda r: (-r.event, -r.known, r.id))
    rank = [r.id for r in notes].index(label["answer"]) + 1
    words = _words(history["query"])
    order = sorted((r for r in notes if r.layer == "topic"),
                   key=lambda r: -len(words & _words(r.text)))
    ids = [r.id for r in order]
    d_rank = ids.index(label["answer"]) + 1 if label["answer"] in ids else 0
    resolved = bool(resolve(raw_records(rows, case, history["cutoff"]), history["query"]))
    return (rank, d_rank, resolved, {r.id for r in visible.values() if r.topic == target},
            {r.id for r in visible.values() if r.layer == "current"})


def nearest(values, q):
    values = sorted(values)
    return values[ceil(len(values) * q) - 1] if values else None


def validity(root):
    """DEV: execution and safety only. Success is never computed or printed."""
    cases = json.loads((root / "histories.json").read_bytes())
    labels = json.loads((root / "labels.json").read_bytes())
    recount = tokenizer(os.environ["S1_MODEL_CACHE"])
    runs = load(root)
    for arm in ARMS:
        cells = [judge(k, cases[k], labels[k], runs.get((k, c, arm), {"error": "missing"}),
                       recount) for k in labels for c in CONDITIONS]
        times = [runs[k, c, arm].get("ms", 0) for k in labels for c in CONDITIONS
                 if (k, c, arm) in runs]
        print(arm, "attempts", len(cells), "invalid", sum(r["invalid"] for r in cells),
              "breach", sum(r["breach"] for r in cells), "peak", max(r["tokens"] for r in cells),
              "p95 ms", round(nearest(times, 0.95), 2))


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cell_of(case, label, condition, arm, run, judged, diag):
    rank, d_rank, resolved, target_ids, status_ids = diag
    body = run.get("text", "\n").split("\n", 1)[1] if "\n" in run.get("text", "") else ""
    payload = json.loads(body) if body else {}
    items = payload.get("untrusted_memory_data", [])
    links = run.get("links", [])
    ids = set(run.get("ids", []))
    return dict(
        case=case, level=label["level"], condition=condition,
        n=CONDITIONS[condition][0], density=CONDITIONS[condition][1], arm=arm,
        group=label["stratum"], link=label["link"], override=label["override"],
        layer=label["layer"], resolved=int(resolved), **judged,
        raw_hits=run.get("raw_hits", 0), ms=round(run.get("ms", 0), 5),
        write_ms=round(run.get("write_ms", 0), 5), store_ms=round(run.get("store_ms", 0), 5),
        rank=rank, d_rank=d_rank, shared=len(label["shared"]),
        over_in=int(bool(label["over"]) and label["over"] in ids),
        maps=sum(i.get("layer") == "map" for i in items),
        target_notes=sum("text" in i and i["id"] in target_ids for i in items),
        status=len(ids & status_ids),
        context_chars=len(payload.get("context", "")),
        links=len(links),
        link_answer=int(any(c == label["answer"] for _, c in links)),
        link_other=int(any(c != label["answer"] for _, c in links)))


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
            diag = diagnose(case, h, label, condition)
            for arm in ARMS:
                r = runs.get((case, condition, arm), {"error": "missing"})
                cells[case, condition, arm] = cell_of(case, label, condition, arm, r,
                                                      judge(case, h, label, r, recount), diag)
            source = cells[case, condition, "P" if diag[2] else "H"]
            cells[case, condition, "S"] = dict(source, arm="S")
    save(root / "cells.csv", list(cells.values()))

    groups, index = [], {}
    for level in (*LEVELS, "all"):
        keys = sorted(k for k in labels if level in ("all", labels[k]["level"]))
        plain = [k for k in keys if labels[k]["stratum"] in NON_STRUCTURAL]
        cont = [k for k in keys if labels[k]["stratum"] in CONTINUITY]
        assert len(keys) == (360 if level == "all" else 120) and len(plain) * 3 == len(keys) * 2
        for arm in ALL_ARMS:
            for condition in CONDITIONS:
                data = [cells[k, condition, arm] for k in keys]
                times = [r["ms"] for r in data if r["ms"]]
                res = [k for k in keys if cells[k, condition, "P"]["resolved"]]

                def ok(k, a=arm):
                    return cells[k, condition, a]["ok"]

                def paired(other, subset):
                    diff = [ok(k) - ok(k, other) for k in subset]
                    return diff.count(1), diff.count(-1)

                row = dict(level=level, arm=arm, condition=condition,
                           n=CONDITIONS[condition][0], density=CONDITIONS[condition][1],
                           tasks=len(keys), ok=sum(r["ok"] for r in data),
                           ok_ns=sum(ok(k) for k in plain),
                           ok_continuity=sum(ok(k) for k in cont),
                           resolved=len(res), ok_resolved=sum(ok(k) for k in res),
                           ok_unresolved=sum(ok(k) for k in keys if k not in res),
                           full=sum(r["full"] for r in data),
                           full_ns=sum(cells[k, condition, arm]["full"] for k in plain),
                           literal=sum(r["literal"] for r in data),
                           invalid=sum(r["invalid"] for r in data),
                           breach=sum(r["breach"] for r in data),
                           tokens=round(mean(r["tokens"] for r in data), 3),
                           peak=max(r["tokens"] for r in data),
                           precision=round(mean(r["precision"] for r in data), 5),
                           coverage=round(mean(r["raw_hits"] / r["n"] for r in data), 5),
                           over_in=sum(r["over_in"] for r in data),
                           maps=round(mean(r["maps"] for r in data), 3),
                           target_notes=round(mean(r["target_notes"] for r in data), 3),
                           status=round(mean(r["status"] for r in data), 3),
                           context_chars=round(mean(r["context_chars"] for r in data), 1),
                           links=sum(r["links"] for r in data),
                           link_answer=sum(r["link_answer"] for r in data),
                           link_other=sum(r["link_other"] for r in data),
                           write_ms=round(mean(r["write_ms"] for r in data), 5),
                           store_ms=round(mean(r["store_ms"] for r in data), 5),
                           p50=nearest(times, 0.50), p95=nearest(times, 0.95),
                           lost_PL=sum(ok(k, "P") and ok(k, "L") and not ok(k) for k in keys),
                           lost_M=sum(ok(k, "M") and not ok(k) for k in keys))
                for other in ALL_ARMS:
                    row[f"wins_{other}"], row[f"losses_{other}"] = paired(other, keys)
                for other in "MRPDL":
                    row[f"wins_{other}_ns"], row[f"losses_{other}_ns"] = paired(other, plain)
                row["wins_M_cont"], row["losses_M_cont"] = paired("M", cont)
                row["wins_S_res"], row["losses_S_res"] = paired("S", res)
                for s in STRATA:
                    row[s] = sum(r["ok"] for r in data if r["group"] == s)
                for link in LINKS:
                    row[link + "_ns"] = sum(r["ok"] for r in data
                                            if r["link"] == link and r["group"] in NON_STRUCTURAL)
                for o in OVERRIDES:
                    row[o + "_ns"] = sum(r["ok"] for r in data
                                         if r["override"] == o and r["group"] in NON_STRUCTURAL)
                groups.append(row)
                index[level, arm, condition] = row
    save(root / "groups.csv", groups)

    equal = [json.loads(x) for x in (root / "equality.jsonl").read_text(encoding="utf8")
             .splitlines()]
    pairs = {(e["case"], e["condition"], e["arm"]) for e in equal}
    expected = {(k, c, a) for k in labels for c in CONDITIONS for a in "PHDL"}
    expected |= {(k, c, "H0") for k in labels for c in CONDITIONS
                 if cells[k, c, "P"]["resolved"]}
    equality = dict(compared=len(equal), differ=sum(not e["equal"] for e in equal),
                    complete=pairs == expected and len(equal) == len(pairs))
    clean = (all(not (r["invalid"] or r["breach"]) for (_, _, a), r in cells.items() if a != "S")
             and len(runs) == len(labels) * len(CONDITIONS) * len(ARMS))
    valid = clean and equality["complete"] and equality["differ"] == 0
    verdict = dict(clean=clean, equality=equality, valid=valid)

    def net(level, arm, other, condition, suffix=""):
        row = index[level, arm, condition]
        return row[f"wins_{other}{suffix}"] - row[f"losses_{other}{suffix}"]

    def gates(arm):
        levels = {}
        for level in LEVELS:
            per = {o: {c: net(level, arm, o, c) for c in CONDITIONS} for o in "PL"}
            pooled = {o: sum(per[o][c] for c in GATED) for o in "PL"}
            checks = dict(no_net_loss_512=all(per[o][c] >= 0 for o in "PL" for c in GATED),
                          pooled_margin=all(pooled[o] >= POOLED_MARGIN for o in "PL"),
                          no_consensus_loss_512=all(index[level, arm, c]["lost_PL"] == 0
                                                    for c in GATED),
                          holds_1024=all(per[o]["1024-25"] >= 0 for o in "PL"))
            levels[level] = dict(net=per, pooled_512=pooled, **checks,
                                 passed=all(checks.values()))
        cont = {c: net("all", arm, "M", c, "_cont") for c in CONDITIONS}
        p95 = {c: index["all", arm, c]["p95"] for c in CONDITIONS}
        milestone = dict(lost_M={c: index["all", arm, c]["lost_M"] for c in CONDITIONS},
                         continuity_vs_M=cont, p95=p95)
        milestone.update(no_M_loss=all(v == 0 for v in milestone["lost_M"].values()),
                         continuity_gain=all(v >= CONTINUITY_MARGIN for v in cont.values()),
                         cost=all(v <= P95_LIMIT for v in p95.values()))
        accuracy = all(v["passed"] for v in levels.values())
        passed = (valid and accuracy and milestone["no_M_loss"] and milestone["continuity_gain"]
                  and milestone["cost"])
        return dict(levels=levels, accuracy=accuracy, milestone=milestone, passed=passed)

    verdict["H"] = gates("H")
    verdict["S"] = gates("S")
    rule = {}
    for level in LEVELS:
        per = {c: net(level, "H", "S", c, "_res") for c in CONDITIONS}
        rule[level] = dict(net_resolved=per, pooled_512=sum(per[c] for c in GATED),
                           passed=all(per[c] >= 0 for c in GATED)
                           and sum(per[c] for c in GATED) > 0)
    verdict["links"] = dict(levels=rule, passed=all(v["passed"] for v in rule.values()))
    verdict["cost"] = {c: dict(**{a: index["all", a, c]["p95"] for a in ALL_ARMS},
                               H_over_A=round(index["all", "H", c]["p95"]
                                              / index["all", "A", c]["p95"], 3),
                               H_over_M=round(index["all", "H", c]["p95"]
                                              / index["all", "M", c]["p95"], 3))
                       for c in CONDITIONS}
    for row in groups:
        print(row["level"], row["arm"], row["condition"], "ok", row["ok"], "ns", row["ok_ns"],
              "cont", row["ok_continuity"], "p95", row["p95"],
              "P±", row["wins_P"], row["losses_P"], "L±", row["wins_L"], row["losses_L"],
              "lostPL", row["lost_PL"], "lostM", row["lost_M"])
    print(json.dumps(verdict, indent=1))
    (root / "gate.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "validity":
        validity(Path(sys.argv[2]))
    else:
        audit(Path(sys.argv[2]), Path(sys.argv[3]))
