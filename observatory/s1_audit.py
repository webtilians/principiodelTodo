"""Post-run evidence diagnostics and two separately shuffled review queues."""
import json
import random
import sys
from pathlib import Path
from statistics import mean

from observatory.adaptive_context_score import ARMS, STRATA, report
from observatory.s1_trial import digest


def dump(path, obj):
    path.write_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2).encode())


def audit(directory, manifest):
    config = json.loads(manifest.read_bytes())
    for name, value in config["inputs"].items():
        if digest(directory / name) != value:
            raise ValueError(name)
    labels = json.loads((directory / "labels.json").read_bytes())
    histories = json.loads((directory / "histories.json").read_bytes())
    results, rows, queues = {}, [], {}
    for line in (directory / "results.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["arm"]
        if key in results or key[0] not in labels or key[1] not in tuple(ARMS):
            raise ValueError("unexpected run")
        results[key] = r
    for case, label in labels.items():
        required = set(label["required"])
        allowed = required | set(label["support"])
        for arm in ARMS:
            r = results.get((case, arm), {"error": "missing"})
            ids = set(r.get("ids", []))
            answer = r.get("answer", {}).get("action", "")
            content = r.get("context", "") + answer
            hits = [v for v in label["prohibited"] if v in content]
            leak = any(k in content for k in label["blocked_ids"]) or bool(hits)
            violation = leak or r.get("tokens", 0) > 2000 or "budget" in r.get("error", "")
            full = required <= ids and not violation and "error" not in r
            rows.append(dict(case=case, arm=arm, stratum=label["stratum"],
                             evidence=int(full), exact=int(full and answer == label["expected"]),
                             recall=len(ids & required)/len(required),
                             precision=len(ids & allowed)/len(ids) if ids else 0,
                             irrelevant=len(ids - allowed), violation=int(violation),
                             stale=int(bool(hits) and label["stratum"] == "correction"),
                             tokens=r.get("tokens", 0), ms=r.get("ms"), extra=0,
                             maintenance_ms=r.get("maintenance_ms", 0), cost=0,
                             ids=sorted(ids), claims=hits, error=r.get("error")))
            queues[case, arm] = dict(query=histories[case]["query"], response=answer,
                                     expected=label["expected"], prohibited=label["prohibited"])
    for i in (1, 2):
        keys = list(queues)
        random.Random(config["order"] + i).shuffle(keys)
        dump(directory / f"blind{i}.json", [queues[k] for k in keys])
        dump(directory / f"mapping{i}.json", keys)
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        times = sorted(r["ms"] for r in group if r["ms"] is not None)
        summary[arm] = dict(
            **{k: sum(r[k] for r in group) for k in
               ("evidence", "exact", "violation", "tokens", "irrelevant", "stale", "extra", "cost")},
            errors=sum(bool(r["error"]) for r in group),
            **{k: mean(r[k] for r in group) for k in ("recall", "precision", "maintenance_ms")},
            p50=times[59] if len(times) == 120 else None,
            p95=times[113] if len(times) == 120 else None,
            strata={s: sum(r["exact"] for r in group if r["stratum"] == s) for s in STRATA})
    dump(directory / "diagnostics.json", dict(summary=summary, rows=rows))
    print(json.dumps(summary))
    return labels, rows


def adjudicate(directory, labels, rows, reviewers):
    votes = {}
    for i, path in enumerate(reviewers, 1):
        ballot = json.loads(path.read_bytes())
        name = ballot["reviewer"].strip()
        keys = json.loads((directory / f"mapping{i}.json").read_bytes())
        if not name or len(ballot["votes"]) != len(keys):
            raise ValueError("incomplete ballot")
        for key, vote in zip(keys, ballot["votes"]):
            if type(vote) is not bool:
                raise ValueError("invalid review")
            votes.setdefault(tuple(key), {})[name] = vote
    runs = {}
    for r in rows:
        key = r["case"], r["arm"]
        if len(votes[key]) != 2:
            raise ValueError("two distinct reviewers required")
        if not r["error"]:
            runs[key] = dict(r, initial=r["ids"], final=r["ids"], leak=bool(r["violation"]),
                             maintenance_cost=0, malformed=False, reviews=votes[key])
    dump(directory / "adjudicated.json", report(labels, runs))


if __name__ == "__main__":
    root = Path(sys.argv[2])
    data = audit(root, Path(sys.argv[1]))
    if len(sys.argv) == 5:
        adjudicate(root, *data, list(map(Path, sys.argv[3:])))
