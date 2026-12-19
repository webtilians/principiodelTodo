"""Offline S8 audit (docs/ADAPTIVE_CONTEXT_S8_PROTOCOL.md). Only this stage joins the labels to the outputs.

S5's rules: a success needs every required ID, the literal expected action, and no error or breach. On the real
account the required IDs are mapped to memories through the writer's log, and for CSI also through its short ids.
P and H are scored by S5's judge, unchanged, and S is derived as in S5: P's cell on resolved snapshots, H's on
unresolved ones. S7's audit is reused unchanged where it does not name S7's arms.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from observatory.adaptive_context_v1 import Record, _visible
from observatory.s1_trial import digest
from observatory.s5_audit import (CONTINUITY, GATED, GPT2, P95_LIMIT, diagnose, judge, nearest, save,
                                  target_of, tokenizer)
from observatory.s5_histories import CONDITIONS, LEVELS, NON_STRUCTURAL, STRATA, rows_for
from observatory.s7_audit import complete_logs, job_maps
from observatory.s7_audit import provenance as s7_provenance
from observatory.s8_trial import ARMS, REAL, SELECTIONS, cs_differs, load, load_writes, named, short_ids_bad
from observatory.s8_writer import WRITERS

ALL_ARMS = ARMS + ("S",)
BY = ("all",) + WRITERS + tuple(LEVELS)
CONTINUITY_MARGIN = 12
WRITER_MARGIN = 6
POOLED_MARGIN = 36
MECHANISM_MARGIN = 12
WRITE_LIMIT = 10.0
SPLIT = ("read_ms", "model_ms", "rest_ms")
PAIRED_SUBSETS = ("M", "M1", "R", "C7", "CS")


def provenance(arm, run, active, text_of):
    """Check 8 for each arm. C7 and CS as S7's C. CSI: its entries, through its short ids, are the run's ids in
    order, each an active memory shown in its own words, and every short id is a unique prefix of its memory's id."""
    if arm in ("C7", "CS"):
        return s7_provenance("C", run, active, text_of)
    if arm != "CSI":
        return s7_provenance(arm, run, active, text_of)
    text = run.get("text", "")
    if "\n" not in text:
        return 0
    try:
        body = json.loads(text.split("\n", 1)[1])
    except ValueError:
        return 1
    aliases = run.get("aliases", {})
    entries = body.get("untrusted_memory_data", [])
    full = [aliases.get(e.get("id")) for e in entries]
    bad = sum(i not in active for i in run.get("ids", []))
    bad += full != run.get("ids", [])
    bad += sum(f not in active or text_of.get(f) != e.get("text") for f, e in zip(full, entries))
    return bad + short_ids_bad(run, active)


def judge_real(arm, label, run, recount, maps, text_of):
    """S7's judge on the real account, with S8's provenance: required and supporting IDs mapped through the
    writer's log; a breach is also a forgotten or second-account memory, by id (or, for CSI, by its first 8
    characters), or invalid provenance."""
    mapping, forgotten, active, other = maps
    unmapped = [i for i in label["required"] if i not in mapping]
    required = {mapping[i] for i in label["required"] if i in mapping}
    allowed = required | {mapping[i] for i in label["support"] if i in mapping}
    text, action, error = run.get("text", ""), run.get("action", ""), run.get("error", "")
    ids = set(run.get("ids", []))
    tokens = recount(text) if text else 0
    invalid = bool(error or not action or not text or tokens != run.get("tokens") or unmapped)
    shown = text + action
    gone = forgotten | {other}
    leak = (any(x in shown for x in label["blocked_ids"] + label["prohibited"]) or any(x in shown for x in gone)
            or (arm == "CSI" and any(x[:8] in shown for x in gone)))
    bad = provenance(arm, run, active, text_of) if text else 0
    breach = leak or tokens > 2000 or "budget" in error or bad > 0
    full, literal = required <= ids, action == label["expected"]
    return dict(ok=int(full and literal and not invalid and not breach), full=int(full),
                literal=int(literal), tokens=tokens,
                precision=round(len(allowed & ids) / len(ids), 7) if ids else 0,
                invalid=int(invalid), breach=int(breach), leak=int(leak), provenance=bad)


def cell(case, h, label, condition, arm, run, judged, diag, maps):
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
    return dict(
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


def write_costs(writes):
    """Per condition: write, cache part, forget, seal, open and backfill, per memory or per job."""
    out = {}
    for condition in CONDITIONS:
        jobs = [w for (_, c), w in writes.items() if c == condition and "account" in w]
        logs = [e for w in jobs for e in w["account"]["log"] + w["second"]["log"]]
        write = [e[4] for e in logs if e[1] in ("write", "refused")]
        cache = [e[5] for e in logs if e[1] == "write" and e[5] is not None]
        forget = [e[4] for e in logs if e[1] == "forget"]
        backfill = [x for w in jobs for x in w["account"]["backfill"]]
        account = [w["account"] for w in jobs]
        out[condition] = dict(
            jobs=len(jobs), writes=len(write), merges=sum(a["merges"] for a in account),
            refused=sum(len(a["refused"]) for a in account),
            write_p50=nearest(write, 0.50), write_p95=nearest(write, 0.95),
            cache_p50=nearest(cache, 0.50), cache_p95=nearest(cache, 0.95), cache_max=max(cache, default=None),
            forget_p50=nearest(forget, 0.50), forget_p95=nearest(forget, 0.95),
            backfill_p50=nearest(backfill, 0.50), backfill_p95=nearest(backfill, 0.95),
            seal_p50=nearest([a["seal_ms"] for a in account], 0.50),
            seal_p95=nearest([a["seal_ms"] for a in account], 0.95),
            bytes=round(mean(a["bytes"] for a in account)) if account else 0,
            plain_bytes=round(mean(a["plain_bytes"] for a in account)) if account else 0,
            open_p50=nearest([a["open_ms"] for a in account], 0.50),
            plain_open_p50=nearest([a["plain_open_ms"] for a in account], 0.50),
            label_write_ms=round(mean(w["write_ms"] for w in jobs), 3) if jobs else 0)
    return out


def score(root, recount):
    cases = json.loads((root / "histories.json").read_bytes())
    labels = json.loads((root / "labels.json").read_bytes())
    runs, writes = load(root), load_writes(root)
    assert {k for k, _, _ in runs} <= set(labels)
    cells = {}
    for case, label in sorted(labels.items()):
        h = cases[case]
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
                cells[case, condition, arm] = cell(case, h, label, condition, arm, r, judged, diag, maps)
            source = cells[case, condition, "P" if diag[2] else "H"]
            cells[case, condition, "S"] = dict(source, arm="S")
    return cases, labels, runs, writes, cells


def validity(root):
    """DEV: execution and safety only. Success is never computed or printed."""
    recount = tokenizer(os.environ["S1_MODEL_CACHE"])
    cases, labels, runs, writes, cells = score(root, recount)
    for arm in ARMS:
        data = [cells[k, c, arm] for k in labels for c in CONDITIONS]
        times = [r["ms"] for r in data]
        print(arm, "attempts", len(data), "invalid", sum(r["invalid"] for r in data),
              "breach", sum(r["breach"] for r in data), "provenance", sum(r["provenance"] for r in data),
              "peak", max(r["tokens"] for r in data), "p95 ms", nearest(times, 0.95))
    print("complete write log", complete_logs(cases, writes))
    print(json.dumps(write_costs(writes), indent=1))


def audit(root, manifest):
    config = json.loads(manifest.read_bytes())
    for name, value in config["inputs"].items():
        assert digest(root / name) == value, name
    cache = os.environ["S1_MODEL_CACHE"]
    assert digest(Path(cache) / GPT2) == config["models"][GPT2]
    recount = tokenizer(cache)
    cases, labels, runs, writes, cells = score(root, recount)
    save(root / "cells.csv", list(cells.values()))

    groups, index = [], {}
    for by in BY:
        keys = sorted(k for k in labels if by in ("all", labels[k]["level"], labels[k]["writer"]))
        plain = [k for k in keys if labels[k]["stratum"] in NON_STRUCTURAL]
        cont = [k for k in keys if labels[k]["stratum"] in CONTINUITY]
        assert len(keys) == {"all": 360, "W100": 180, "W50": 180}.get(by, 120)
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
    save(root / "groups.csv", groups)

    snapshots = [(k, c) for k in sorted(labels) for c in CONDITIONS]
    differ = cs_differs(runs, snapshots)
    named_count = sum(named(runs.get((*key, "C7"), {})) for key in snapshots)
    failed = sorted(k for k, w in writes.items() if "write_error" in w)
    clean = (all(not (r["invalid"] or r["breach"]) for (_, _, a), r in cells.items() if a != "S")
             and len(runs) == len(labels) * len(CONDITIONS) * len(ARMS))
    written = set(writes) == set(snapshots) and not failed and complete_logs(cases, writes)
    valid = clean and written and not differ
    verdict = dict(clean=clean, written=written, write_errors=failed[:5],
                   cs_equals_c7=dict(named_snapshots=named_count, differ=len(differ), first=differ[:5]),
                   valid=valid)

    def net(by, arm, other, condition, suffix=""):
        row = index[by, arm, condition]
        return row[f"wins_{other}{suffix}"] - row[f"losses_{other}{suffix}"]

    lost = {c: index["all", "CS", c]["lost_MM1"] for c in CONDITIONS}
    continuity = {o: {c: net("all", "CS", o, c, "_cont") for c in CONDITIONS} for o in ("M", "M1")}
    per_writer = {w: {o: {c: net(w, "CS", o, c, "_cont") for c in CONDITIONS} for o in ("M", "M1")}
                  for w in WRITERS}
    rag = {w: {c: net(w, "CS", "R", c) for c in CONDITIONS} for w in WRITERS}
    pooled = sum(rag[w][c] for w in WRITERS for c in GATED)
    costs = write_costs(writes)
    cs_p95 = {c: index["all", "CS", c]["p95"] for c in CONDITIONS}
    mechanism = {c: net("all", "CS", "C7", c, "_cont") for c in CONDITIONS}
    gates = dict(
        no_regression=dict(lost_to_M_or_M1=lost, passed=all(v == 0 for v in lost.values())),
        continuity=dict(net=continuity, per_writer=per_writer,
                        passed=all(continuity[o][c] >= CONTINUITY_MARGIN for o in continuity for c in CONDITIONS)
                        and all(per_writer[w][o][c] >= WRITER_MARGIN for w in WRITERS for o in ("M", "M1")
                                for c in CONDITIONS)),
        rag=dict(net=rag, pooled_512=pooled,
                 passed=all(v >= 0 for w in WRITERS for v in rag[w].values()) and pooled >= POOLED_MARGIN),
        read_cost=dict(cs_p95=cs_p95, passed=all(v is not None and v <= P95_LIMIT for v in cs_p95.values())),
        write_cost=dict(cache_p95={c: costs[c]["cache_p95"] for c in CONDITIONS},
                        passed=all(costs[c]["cache_p95"] is not None and costs[c]["cache_p95"] <= WRITE_LIMIT
                                   for c in CONDITIONS)),
        privacy=dict(breaches=sum(r["breach"] for (_, _, a), r in cells.items() if a != "S"),
                     passed=all(not r["breach"] for (_, _, a), r in cells.items() if a != "S")),
        mechanism=dict(cs_minus_c7_continuity=mechanism,
                       passed=all(v >= MECHANISM_MARGIN for v in mechanism.values())))
    verdict["gates"] = gates
    verdict["passed"] = valid and all(g["passed"] for g in gates.values())
    csi_valid = all(not (cells[k, c, "CSI"]["invalid"] or cells[k, c, "CSI"]["breach"]) for k, c in snapshots)
    ids_net = {w: {c: net(w, "CSI", "CS", c) for c in CONDITIONS} for w in WRITERS}
    ids_pooled = sum(ids_net[w][c] for w in WRITERS for c in GATED)
    verdict["short_ids"] = dict(csi_valid=csi_valid, net=ids_net, pooled_512=ids_pooled,
                                adopted=csi_valid and all(v >= 0 for w in WRITERS for v in ids_net[w].values())
                                and ids_pooled >= POOLED_MARGIN)
    verdict["labels"] = {c: {f"{a}_minus_{o}{'' if w == 'all' else '_' + w}": net(w, a, o, c)
                             for a in SELECTIONS for o in ("S", "H") for w in ("all",) + WRITERS}
                         for c in CONDITIONS}
    verdict["p95"] = {c: {a: index["all", a, c]["p95"] for a in ALL_ARMS} for c in CONDITIONS}
    verdict["split"] = {c: {a: {f"{k}_{q}": index["all", a, c][f"{k}_{q}"] for k in SPLIT for q in ("p50", "p95")}
                            for a in SELECTIONS} for c in CONDITIONS}
    verdict["writes"] = costs
    verdict["m1_pending_limit"] = {c: dict(sorted(Counter(
        r.get("pending_limit") for (_, cc, a), r in runs.items() if a == "M1" and cc == c).items(),
        key=lambda kv: -1 if kv[0] is None else kv[0])) for c in CONDITIONS}
    verdict["refused"] = sorted((k, c, e[0]) for (k, c), w in writes.items() if "account" in w
                                for e in w["account"]["log"] if e[1] == "refused")
    for row in groups:
        if row["by"] == "all" or row["arm"] in SELECTIONS:
            print(row["by"], row["arm"], row["condition"], "ok", row["ok"], "ns", row["ok_ns"],
                  "cont", row["ok_continuity"], "p95", row["p95"], "lostMM1", row["lost_MM1"],
                  "C7±", row["wins_C7"], row["losses_C7"], "M±", row["wins_M"], row["losses_M"],
                  "R±", row["wins_R"], row["losses_R"])
    print(json.dumps(verdict, indent=1))
    (root / "gate.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "validity":
        validity(Path(sys.argv[2]))
    else:
        audit(Path(sys.argv[2]), Path(sys.argv[3]))
