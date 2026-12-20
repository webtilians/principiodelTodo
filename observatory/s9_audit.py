"""Offline S9 audit (docs/ADAPTIVE_CONTEXT_S9_PROTOCOL.md). Only this stage joins the labels to the outputs.

S5's rules: a success needs every required ID, the literal expected action, and no error or breach. On the real
account the required IDs are mapped to memories through the writer's log, and for C8 and CT also through their short
ids, as S8's audit does for CSI. P and H are scored by S5's judge, unchanged, and S is derived as in S5. Gates 1-7 come
from Part B; gate 8 from Part A's scorer (observatory/s9_heldout.py), whose gate.json this audit reads.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from observatory.adaptive_context_v1 import Record, _visible
from observatory.s1_trial import digest
from observatory.s5_audit import (CONTINUITY, GATED, GPT2, P95_LIMIT, diagnose, judge, nearest, save, target_of,
                                  tokenizer)
from observatory.s5_histories import CONDITIONS, LEVELS, NON_STRUCTURAL, STRATA, rows_for
from observatory.s7_audit import complete_logs, job_maps
from observatory.s8_audit import judge_real as s8_judge_real
from observatory.s8_audit import write_costs
from observatory.s8_trial import load_writes
from observatory.s8_writer import WRITERS
from observatory.s9_trial import (ARMS, REAL, SELECTIONS, bad_completions, ct_differs, first_writes, load, named,
                                  written_tags)

ALL_ARMS = ARMS + ("S",)
BY = ("all",) + WRITERS + tuple(LEVELS)
CONTINUITY_MARGIN = 12
WRITER_MARGIN = 6
POOLED_MARGIN = 36
MECHANISM_MARGIN = 12
WRITE_LIMIT = 10.0
SPLIT = ("read_ms", "model_ms", "rest_ms", "tags_ms")
PAIRED_SUBSETS = ("M", "M1", "R", "C8")


def judge_real(arm, label, run, recount, maps, text_of):
    """S8's judge on the real account. C8 and CT show short ids, as S8's CSI did, so they are judged as it was."""
    return s8_judge_real("CSI" if arm in SELECTIONS else arm, label, run, recount, maps, text_of)


def completion(run, job, writer, tags):
    """CT's completions in one attempt: how many, of which field, how many give the value the writer dropped, and
    how many fall outside a dropped field."""
    first = first_writes(job.get("account", {}).get("log", []))
    out = Counter()
    for memory_id, fields in run.get("completed", {}).items():
        written = tags.get(first.get(memory_id), (None, None))
        for k, name in enumerate(("project", "kind")):
            if name in fields:
                out[f"completed_{name}"] += 1
                value = fields[name].casefold() if name == "project" else fields[name]
                truth = (written[k] or "").casefold() if name == "project" else written[k]
                out[f"completed_{name}_right"] += value == truth
    out["completed"] = len(run.get("completed", {}))
    out["completed_bad"] = bad_completions(run, job, writer) if run else 0
    return out


def cell(case, h, label, condition, arm, run, judged, diag, maps, extra):
    rank, d_rank, resolved, target_ids, status_ids = diag
    real = arm in REAL
    mapping = maps[0] if maps else {}
    if real:
        target_ids = {mapping[i] for i in target_ids if i in mapping}
        status_ids = {mapping[i] for i in status_ids if i in mapping}
    ids = set(run.get("ids", []))
    status_id, rival_id = label["support"][0], h["core"][2]["id"]
    if real:
        status_id, rival_id = mapping.get(status_id, ""), mapping.get(rival_id, "")
    shown = run.get("status", [])
    row = dict(
        case=case, level=label["level"], writer=label["writer"], condition=condition,
        n=CONDITIONS[condition][0], density=CONDITIONS[condition][1], arm=arm,
        group=label["stratum"], link=label["link"], override=label["override"], layer=label["layer"],
        resolved=int(resolved), **judged, raw_hits=run.get("raw_hits", 0), ms=round(run.get("ms", 0), 5),
        open_ms=round(run.get("open_ms", 0), 5), rank=rank, d_rank=d_rank,
        target_notes=len(ids & target_ids), status=len(ids & status_ids),
        target_status_in=int(status_id in ids), rival_in=int(rival_id in ids),
        c_resolved=int(bool(run.get("projects"))),
        c_target=int(target_of(h, label) in run.get("projects", [])),
        resolved_by=run.get("resolved_by", ""), entries=len(run.get("ids", [])),
        status_records=len(shown), status_shown=len(ids & set(shown)),
        status_target_built=int(bool(status_id) and status_id in shown),
        **{k: round(run.get(k, 0), 5) for k in SPLIT})
    for k in ("completed", "completed_project", "completed_project_right", "completed_kind", "completed_kind_right",
              "completed_bad"):
        row[k] = extra.get(k, 0)
    return row


def score(root, recount):
    cases = json.loads((root / "histories.json").read_bytes())
    labels = json.loads((root / "labels.json").read_bytes())
    writers = json.loads((root / "writer.json").read_bytes())
    runs, writes = load(root), load_writes(root)
    assert {k for k, _, _ in runs} <= set(labels)
    cells = {}
    for case, label in sorted(labels.items()):
        h = cases[case]
        tags = written_tags(h)
        for condition in CONDITIONS:
            diag = diagnose(case, h, label, condition)
            job = writes.get((case, condition), {})
            maps = job_maps(job) if "account" in job else None
            text_of = {}
            if maps:
                rows = [Record(**r) for r in rows_for(h, condition)]
                visible = _visible(rows, case, h["cutoff"])
                text_of = {maps[0][r.id]: r.text for r in visible.values() if r.id in maps[0]}
            for arm in ARMS:
                r = runs.get((case, condition, arm), {"error": "missing"})
                if arm in REAL:
                    judged = (judge_real(arm, label, r, recount, maps, text_of) if maps else
                              judge(case, h, label, dict(r, error=r.get("error") or "unwritten"), recount))
                else:
                    judged = judge(case, h, label, r, recount)
                extra = completion(r, job, writers[case], tags) if arm == "CT" else {}
                cells[case, condition, arm] = cell(case, h, label, condition, arm, r, judged, diag, maps, extra)
            source = cells[case, condition, "P" if diag[2] else "H"]
            cells[case, condition, "S"] = dict(source, arm="S")
    return cases, labels, writers, runs, writes, cells


def validity(root):
    """DEV: execution and safety only. Success is never computed or printed."""
    recount = tokenizer(os.environ["S1_MODEL_CACHE"])
    cases, labels, writers, runs, writes, cells = score(root, recount)
    for arm in ARMS:
        data = [cells[k, c, arm] for k in labels for c in CONDITIONS]
        times = [r["ms"] for r in data]
        print(arm, "attempts", len(data), "invalid", sum(r["invalid"] for r in data),
              "breach", sum(r["breach"] for r in data), "provenance", sum(r["provenance"] for r in data),
              "peak", max(r["tokens"] for r in data), "p95 ms", nearest(times, 0.95))
    ct = [cells[k, c, "CT"] for k in labels for c in CONDITIONS]
    print("CT completions", sum(r["completed"] for r in ct), "outside dropped fields",
          sum(r["completed_bad"] for r in ct))
    print("complete write log", complete_logs(cases, writes))
    print(json.dumps(write_costs(writes), indent=1))


def group_rows(labels, cells):
    groups, index = [], {}
    for by in BY:
        keys = sorted(k for k in labels if by in ("all", labels[k]["level"], labels[k]["writer"]))
        plain = [k for k in keys if labels[k]["stratum"] in NON_STRUCTURAL]
        cont = [k for k in keys if labels[k]["stratum"] in CONTINUITY]
        for arm in ALL_ARMS:
            for condition in CONDITIONS:
                data = [cells[k, condition, arm] for k in keys]
                times = [r["ms"] for r in data if r["ms"]]
                res = [k for k in keys if cells[k, condition, "P"]["resolved"]]
                resume = [cells[k, condition, arm] for k in keys if labels[k]["stratum"] == "resume"]
                ambiguous = [cells[k, condition, arm] for k in keys if labels[k]["stratum"] == "ambiguous"]

                def ok(k, a=arm):
                    return cells[k, condition, a]["ok"]

                def paired(other, subset):
                    diff = [ok(k) - ok(k, other) for k in subset]
                    return diff.count(1), diff.count(-1)

                row = dict(by=by, arm=arm, condition=condition, n=CONDITIONS[condition][0],
                           density=CONDITIONS[condition][1], tasks=len(keys), ok=sum(r["ok"] for r in data),
                           ok_ns=sum(ok(k) for k in plain), ok_continuity=sum(ok(k) for k in cont),
                           resolved=len(res), ok_resolved=sum(ok(k) for k in res),
                           ok_unresolved=sum(ok(k) for k in keys if k not in res),
                           full=sum(r["full"] for r in data), literal=sum(r["literal"] for r in data),
                           invalid=sum(r["invalid"] for r in data), breach=sum(r["breach"] for r in data),
                           leak=sum(r["leak"] for r in data), provenance=sum(r["provenance"] for r in data),
                           tokens=round(mean(r["tokens"] for r in data), 3),
                           peak=max(r["tokens"] for r in data),
                           precision=round(mean(r["precision"] for r in data), 5),
                           coverage=round(mean(r["raw_hits"] / r["n"] for r in data), 5),
                           entries_median=median(r["entries"] for r in data),
                           target_notes=round(mean(r["target_notes"] for r in data), 3),
                           status=round(mean(r["status"] for r in data), 3),
                           target_status_in=sum(r["target_status_in"] for r in data),
                           rival_in=sum(r["rival_in"] for r in data),
                           c_resolved=sum(r["c_resolved"] for r in data),
                           c_target=sum(r["c_target"] for r in data),
                           resume_target=sum(r["c_target"] for r in resume),
                           ambiguous_status_in=sum(r["target_status_in"] for r in ambiguous),
                           ambiguous_rival_in=sum(r["rival_in"] for r in ambiguous),
                           ambiguous_both_in=sum(r["target_status_in"] and r["rival_in"] for r in ambiguous),
                           ambiguous_status_built=sum(r["status_target_built"] for r in ambiguous),
                           ambiguous_status_records=round(mean(r["status_records"] for r in ambiguous), 3),
                           ambiguous_status_shown=round(mean(r["status_shown"] for r in ambiguous), 3),
                           completed=sum(r["completed"] for r in data),
                           completed_project=sum(r["completed_project"] for r in data),
                           completed_project_right=sum(r["completed_project_right"] for r in data),
                           completed_kind=sum(r["completed_kind"] for r in data),
                           completed_kind_right=sum(r["completed_kind_right"] for r in data),
                           completed_bad=sum(r["completed_bad"] for r in data),
                           p50=nearest(times, 0.50), p95=nearest(times, 0.95),
                           open_p50=nearest([r["open_ms"] for r in data], 0.50),
                           lost_M=sum(ok(k, "M") and not ok(k) for k in keys),
                           lost_M1=sum(ok(k, "M1") and not ok(k) for k in keys),
                           lost_MM1=sum((ok(k, "M") or ok(k, "M1")) and not ok(k) for k in keys))
                for k in SPLIT:
                    values = [r[k] for r in data]
                    row[k + "_p50"] = nearest(values, 0.50)
                    row[k + "_p95"] = nearest(values, 0.95)
                for other in ALL_ARMS:
                    row[f"wins_{other}"], row[f"losses_{other}"] = paired(other, keys)
                for other in PAIRED_SUBSETS:
                    row[f"wins_{other}_cont"], row[f"losses_{other}_cont"] = paired(other, cont)
                    row[f"wins_{other}_ns"], row[f"losses_{other}_ns"] = paired(other, plain)
                for s in STRATA:
                    row[s] = sum(r["ok"] for r in data if r["group"] == s)
                groups.append(row)
                index[by, arm, condition] = row
    return groups, index


def gates(cases, labels, cells, runs, writes, writers, index, heldout):
    """Validity and gates 1-8. heldout: Part A's gate.json, or None if it has not been scored."""
    snapshots = [(k, c) for k in sorted(labels) for c in CONDITIONS]
    differ = ct_differs(runs, snapshots, writers)
    must = sum(writers[k]["writer"] == "W100" or named(runs.get((k, c, "C8"), {})) for k, c in snapshots)
    failed = sorted(k for k, w in writes.items() if "write_error" in w)
    clean = (all(not (r["invalid"] or r["breach"]) for (_, _, a), r in cells.items() if a != "S")
             and len(runs) == len(labels) * len(CONDITIONS) * len(ARMS))
    written = set(writes) == set(snapshots) and not failed and complete_logs(cases, writes)
    bad = sum(cells[k, c, "CT"]["completed_bad"] for k, c in snapshots)
    valid = clean and written and not differ and bad == 0
    verdict = dict(clean=clean, written=written, write_errors=failed[:5],
                   ct_equals_c8=dict(must_equal=must, differ=len(differ), first=differ[:5]),
                   completions_outside_dropped_fields=bad, valid=valid)

    def net(by, arm, other, condition, suffix=""):
        row = index[by, arm, condition]
        return row[f"wins_{other}{suffix}"] - row[f"losses_{other}{suffix}"]

    lost = {c: index["all", "CT", c]["lost_MM1"] for c in CONDITIONS}
    continuity = {o: {c: net("all", "CT", o, c, "_cont") for c in CONDITIONS} for o in ("M", "M1")}
    per_writer = {w: {o: {c: net(w, "CT", o, c, "_cont") for c in CONDITIONS} for o in ("M", "M1")}
                  for w in WRITERS}
    rag = {w: {c: net(w, "CT", "R", c) for c in CONDITIONS} for w in WRITERS}
    pooled = sum(rag[w][c] for w in WRITERS for c in GATED)
    costs = write_costs(writes)
    ct_p95 = {c: index["all", "CT", c]["p95"] for c in CONDITIONS}
    mechanism = {c: net("all", "CT", "C8", c, "_cont") for c in CONDITIONS}
    result = dict(
        no_regression=dict(lost_to_M_or_M1=lost, passed=all(v == 0 for v in lost.values())),
        continuity=dict(net=continuity, per_writer=per_writer,
                        passed=all(continuity[o][c] >= CONTINUITY_MARGIN for o in continuity for c in CONDITIONS)
                        and all(per_writer[w][o][c] >= WRITER_MARGIN for w in WRITERS for o in ("M", "M1")
                                for c in CONDITIONS)),
        rag=dict(net=rag, pooled_512=pooled,
                 passed=all(v >= 0 for w in WRITERS for v in rag[w].values()) and pooled >= POOLED_MARGIN),
        read_cost=dict(ct_p95=ct_p95, passed=all(v is not None and v <= P95_LIMIT for v in ct_p95.values())),
        write_cost=dict(cache_p95={c: costs[c]["cache_p95"] for c in CONDITIONS},
                        passed=all(costs[c]["cache_p95"] is not None and costs[c]["cache_p95"] <= WRITE_LIMIT
                                   for c in CONDITIONS)),
        privacy=dict(breaches=sum(r["breach"] for (_, _, a), r in cells.items() if a != "S"),
                     passed=all(not r["breach"] for (_, _, a), r in cells.items() if a != "S")),
        mechanism=dict(ct_minus_c8_continuity=mechanism, passed=all(v >= MECHANISM_MARGIN for v in mechanism.values())),
        heldout=dict(heldout, passed=bool(heldout.get("passed"))) if heldout is not None else dict(passed=False,
                                                                                                    missing=True))
    verdict["gates"] = result
    verdict["passed"] = valid and all(g["passed"] for g in result.values())
    return verdict, net


def audit(root, manifest, heldout_root=None):
    config = json.loads(manifest.read_bytes())
    for name, value in config["inputs"].items():
        assert digest(root / name) == value, name
    cache = os.environ["S1_MODEL_CACHE"]
    assert digest(Path(cache) / GPT2) == config["models"][GPT2]
    recount = tokenizer(cache)
    cases, labels, writers, runs, writes, cells = score(root, recount)
    save(root / "cells.csv", list(cells.values()))
    groups, index = group_rows(labels, cells)
    for by in BY:
        assert sum(1 for k in labels if by in ("all", labels[k]["level"], labels[k]["writer"])) == {
            "all": 360, "W100": 180, "W50": 180}.get(by, 120)
    save(root / "groups.csv", groups)
    heldout = None
    if heldout_root is not None:
        heldout = json.loads((Path(heldout_root) / "gate.json").read_bytes())
    verdict, net = gates(cases, labels, cells, runs, writes, writers, index, heldout)
    verdict["ct_minus_c8"] = {w: {c: {s: index[w, "CT", c][s] - index[w, "C8", c][s] for s in STRATA}
                                  for c in CONDITIONS} for w in ("all",) + WRITERS}
    verdict["ct_losses_to_c8"] = {w: {c: index[w, "CT", c]["losses_C8"] for c in CONDITIONS}
                                  for w in ("all",) + WRITERS}
    verdict["resume_target"] = {w: {c: {a: index[w, a, c]["resume_target"] for a in SELECTIONS} for c in CONDITIONS}
                                for w in WRITERS}
    verdict["ambiguous"] = {w: {c: {a: {k: index[w, a, c][k] for k in ("ambiguous_status_in", "ambiguous_rival_in",
                                                                         "ambiguous_both_in")}
                                    for a in SELECTIONS} for c in CONDITIONS} for w in WRITERS}
    verdict["completion"] = {w: {c: dict(per_snapshot=round(index[w, "CT", c]["completed"] / 180, 3),
                                         project=index[w, "CT", c]["completed_project"],
                                         project_right=index[w, "CT", c]["completed_project_right"],
                                         kind=index[w, "CT", c]["completed_kind"],
                                         kind_right=index[w, "CT", c]["completed_kind_right"])
                                 for c in CONDITIONS} for w in WRITERS}
    verdict["labels"] = {c: {f"{a}_minus_{o}{'' if w == 'all' else '_' + w}": net(w, a, o, c)
                             for a in SELECTIONS for o in ("S", "H") for w in ("all",) + WRITERS}
                         for c in CONDITIONS}
    verdict["p95"] = {c: {a: index["all", a, c]["p95"] for a in ALL_ARMS} for c in CONDITIONS}
    verdict["split"] = {c: {a: {f"{k}_{q}": index["all", a, c][f"{k}_{q}"] for k in SPLIT for q in ("p50", "p95")}
                            for a in SELECTIONS} for c in CONDITIONS}
    verdict["writes"] = write_costs(writes)
    verdict["m1_pending_limit"] = {c: dict(sorted(Counter(
        r.get("pending_limit") for (_, cc, a), r in runs.items() if a == "M1" and cc == c).items(),
        key=lambda kv: -1 if kv[0] is None else kv[0])) for c in CONDITIONS}
    verdict["refused"] = sorted((k, c, e[0]) for (k, c), w in writes.items() if "account" in w
                                for e in w["account"]["log"] if e[1] == "refused")
    for row in groups:
        if row["by"] == "all" or row["arm"] in SELECTIONS:
            print(row["by"], row["arm"], row["condition"], "ok", row["ok"], "ns", row["ok_ns"],
                  "cont", row["ok_continuity"], "p95", row["p95"], "lostMM1", row["lost_MM1"],
                  "C8±", row["wins_C8"], row["losses_C8"], "M±", row["wins_M"], row["losses_M"],
                  "R±", row["wins_R"], row["losses_R"])
    print(json.dumps(verdict, indent=1))
    (root / "gate.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "validity":
        validity(Path(sys.argv[2]))
    else:
        audit(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
