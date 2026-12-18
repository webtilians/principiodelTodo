"""Offline S6 audit. Only this stage joins the labels to the outputs.

Scoring, diagnostics and cells are S5's. S is derived as in S5: P's cell on
resolved snapshots, H's on unresolved ones. Replication is read on H's outcomes,
which equal W's when the run is valid; cost is read on W and on the write log.
"""
import json
import os
import sys
from pathlib import Path
from statistics import mean

from observatory.s1_trial import digest
from observatory.s5_audit import (CONTINUITY, CONTINUITY_MARGIN, GATED, GPT2, P95_LIMIT,
                                  POOLED_MARGIN, cell_of, diagnose, judge, nearest, save,
                                  tokenizer)
from observatory.s5_histories import (CONDITIONS, LEVELS, LINKS, NON_STRUCTURAL, OVERRIDES,
                                      STRATA)
from observatory.s6_trial import ARMS, load, load_writes, w_differs

ALL_ARMS = ARMS + "S"
WRITE_LIMIT = 10.0
SPLIT = ("read_ms", "model_ms", "rest_ms")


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
    writes = load_writes(root)
    print("jobs written", len(writes), "records", sum(w["records"] for w in writes.values()))


def write_costs(writes):
    """Per condition: per-memory write cost, commit, bytes per memory, whole cache."""
    out = {}
    for condition in CONDITIONS:
        jobs = [w for (_, c), w in writes.items() if c == condition]
        per = [x for w in jobs for x in w["per_record"]]
        records = sum(w["records"] for w in jobs)
        out[condition] = dict(
            jobs=len(jobs), records=records, p50=nearest(per, 0.50), p95=nearest(per, 0.95),
            max=max(per) if per else None,
            commit_p50=nearest([w["commit_ms"] for w in jobs], 0.50),
            commit_p95=nearest([w["commit_ms"] for w in jobs], 0.95),
            cache_p50=nearest([round(w["cache_ms"], 5) for w in jobs], 0.50),
            cache_p95=nearest([round(w["cache_ms"], 5) for w in jobs], 0.95),
            bytes_per_memory=round(sum(w["bytes"] for w in jobs) / records, 3) if records else 0)
    return out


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
    writes = load_writes(root)
    assert {k for k, _, _ in runs} <= set(labels)
    cells = {}
    for case, label in sorted(labels.items()):
        h = cases[case]
        for condition in CONDITIONS:
            diag = diagnose(case, h, label, condition)
            for arm in ARMS:
                r = runs.get((case, condition, arm), {"error": "missing"})
                cell = cell_of(case, label, condition, arm, r,
                               judge(case, h, label, r, recount), diag)
                cell["cache_ms"] = round(r.get("cache_ms", 0), 5)
                for k in SPLIT:
                    cell[k] = round(r.get(k, 0), 5)
                cells[case, condition, arm] = cell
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
                           target_notes=round(mean(r["target_notes"] for r in data), 3),
                           status=round(mean(r["status"] for r in data), 3),
                           context_chars=round(mean(r["context_chars"] for r in data), 1),
                           links=sum(r["links"] for r in data),
                           link_answer=sum(r["link_answer"] for r in data),
                           link_other=sum(r["link_other"] for r in data),
                           write_ms=round(mean(r["write_ms"] for r in data), 5),
                           store_ms=round(mean(r["store_ms"] for r in data), 5),
                           cache_ms=round(mean(r["cache_ms"] for r in data), 5),
                           p50=nearest(times, 0.50), p95=nearest(times, 0.95),
                           lost_PL=sum(ok(k, "P") and ok(k, "L") and not ok(k) for k in keys),
                           lost_M=sum(ok(k, "M") and not ok(k) for k in keys))
                for k in SPLIT:
                    values = [r[k] for r in data]
                    row[k + "_p50"] = nearest(values, 0.50)
                    row[k + "_p95"] = nearest(values, 0.95)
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
    snapshots = [(k, c) for k in sorted(labels) for c in CONDITIONS]
    differ = w_differs(runs, snapshots)
    w_equal = dict(snapshots=len(snapshots), differ=len(differ), first=differ[:5])
    written = (set(writes) == set(snapshots)
               and all(w["records"] == CONDITIONS[c][0] == len(w["per_record"])
                       for (_, c), w in writes.items()))
    clean = (all(not (r["invalid"] or r["breach"]) for (_, _, a), r in cells.items() if a != "S")
             and len(runs) == len(labels) * len(CONDITIONS) * len(ARMS))
    valid = (clean and written and not differ and equality["complete"]
             and equality["differ"] == 0)
    verdict = dict(clean=clean, written=written, w_equals_h=w_equal, equality=equality,
                   valid=valid)

    def net(level, arm, other, condition, suffix=""):
        row = index[level, arm, condition]
        return row[f"wins_{other}{suffix}"] - row[f"losses_{other}{suffix}"]

    levels = {}
    for level in LEVELS:
        per = {o: {c: net(level, "H", o, c) for c in CONDITIONS} for o in "PL"}
        pooled = {o: sum(per[o][c] for c in GATED) for o in "PL"}
        checks = dict(no_net_loss_512=all(per[o][c] >= 0 for o in "PL" for c in GATED),
                      pooled_margin=all(pooled[o] >= POOLED_MARGIN for o in "PL"),
                      no_consensus_loss_512=all(index[level, "H", c]["lost_PL"] == 0
                                                for c in GATED),
                      holds_1024=all(per[o]["1024-25"] >= 0 for o in "PL"))
        levels[level] = dict(net=per, pooled_512=pooled, **checks, passed=all(checks.values()))
    rule = {}
    for level in LEVELS:
        per = {c: net(level, "H", "S", c, "_res") for c in CONDITIONS}
        rule[level] = dict(net_resolved=per, pooled_512=sum(per[c] for c in GATED),
                           passed=all(per[c] >= 0 for c in GATED)
                           and sum(per[c] for c in GATED) > 0)
    cont = {c: net("all", "H", "M", c, "_cont") for c in CONDITIONS}
    lost_m = {c: index["all", "H", c]["lost_M"] for c in CONDITIONS}
    replication = dict(levels=levels, links=rule, lost_M=lost_m, continuity_vs_M=cont,
                       accuracy=all(v["passed"] for v in levels.values()),
                       links_passed=all(v["passed"] for v in rule.values()),
                       no_M_loss=all(v == 0 for v in lost_m.values()),
                       continuity_gain=all(v >= CONTINUITY_MARGIN for v in cont.values()))
    replication["passed"] = all(replication[k] for k in ("accuracy", "links_passed",
                                                         "no_M_loss", "continuity_gain"))
    costs = write_costs(writes)
    w_p95 = {c: index["all", "W", c]["p95"] for c in CONDITIONS}
    cost = dict(w_p95=w_p95, read_cost=all(v <= P95_LIMIT for v in w_p95.values()),
                write_p95={c: costs[c]["p95"] for c in CONDITIONS},
                write_cost=all(costs[c]["p95"] <= WRITE_LIMIT for c in CONDITIONS),
                h_p95={c: index["all", "H", c]["p95"] for c in CONDITIONS})
    verdict.update(replication=replication, cost=cost, writes=costs,
                   passed=valid and replication["passed"] and cost["read_cost"]
                   and cost["write_cost"])
    verdict["p95"] = {c: dict(**{a: index["all", a, c]["p95"] for a in ARMS},
                              W_over_H=round(w_p95[c] / index["all", "H", c]["p95"], 3),
                              W_over_A=round(w_p95[c] / index["all", "A", c]["p95"], 3),
                              W_over_M=round(w_p95[c] / index["all", "M", c]["p95"], 3),
                              **{f"W_{k}_{q}": index["all", "W", c][f"{k}_{q}"]
                                 for k in SPLIT for q in ("p50", "p95")})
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
