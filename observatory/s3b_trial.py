"""Generate selection from S2 seed order, run blind trials, then score separately."""
import csv
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean

from observatory.adaptive_context_s1 import checkpoint, retrieve, local_models
from observatory.s1_histories import STRATA
from observatory.s1_trial import digest, read
from observatory.s2_trial import snapshot
from observatory.s3b_links import linked

SIZES = (64, 512, 1024)


def selection(root):
    seeds = json.loads((root / "seeds.json").read_bytes())
    # s1_histories.generate draws case ID as first RNG output.
    return [random.Random(seeds[g*6+i]).randbytes(6).hex()
            for g in range(6) for i in ((0, 1, 3, 4) if g == 0 else range(4))]


def run(root, manifest):
    config = json.loads(manifest.read_bytes())
    cache = Path(os.environ["S1_MODEL_CACHE"])
    for base, group in [(Path("."), "code"), (cache, "models")]:
        for name, expected in config[group].items():
            if digest(base / name) != expected:
                raise ValueError(name)
    for name in ("histories.json", "seeds.json"):
        assert config["inputs"][name] == digest(root / name)
    histories = json.loads((root / "histories.json").read_bytes())
    jobs = [(k, n) for k in selection(root) for n in SIZES]
    assert len(set(jobs)) == 72
    rng = random.Random(31017)
    rng.shuffle(jobs)
    count, encode = local_models(cache)
    encode(["warmup"])
    count("warmup")
    with (root / "runs.jsonl").open("x", encoding="utf8") as out:
        for i, (case, n) in enumerate(jobs, 1):
            h = histories[case]
            rows, _ = snapshot(case, h, n)
            arms = ["D", "L"]
            rng.shuffle(arms)
            with tempfile.TemporaryDirectory() as tmp:
                opts = dict(account=case, cutoff=h["cutoff"], database=Path(tmp)/"work.db")
                checkpoint(rows=rows, save=True, path=opts["database"], account=case, cutoff=h["cutoff"])
                for arm in arms:
                    start = time.perf_counter()
                    try:
                        args = dict(opts, query=h["query"], count=count, encode=encode)
                        if arm == "D":
                            p, links = retrieve(rows, arm="D", **args), []
                        else:
                            p, links = linked(rows, **args)
                        answer = read(p)
                        elapsed = (time.perf_counter()-start)*1000
                        result = dict(text=p.rendered, action=answer["action"], ids=p.ids,
                                      tokens=p.tokens, recount=count(p.rendered), links=links)
                    except Exception as exc:
                        elapsed = (time.perf_counter()-start)*1000
                        result = dict(error=repr(exc))
                    result.update(case=case, n=n, arm=arm, ms=elapsed)
                    print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            if i % 6 == 0:
                print(i, "pairs", flush=True)


def audit(root, manifest):
    config = json.loads(manifest.read_bytes())
    assert all(digest(root/k) == v for k,v in config["inputs"].items())
    labels = json.loads((root / "labels.json").read_bytes())
    histories = json.loads((root / "histories.json").read_bytes())
    data = {}
    for line in (root / "runs.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["n"], r["arm"]
        assert key not in data
        data[key] = r
    rows = []
    for case in selection(root):
        label = labels[case]
        allowed = set(label["required"] + label["support"])
        core = {r["id"]: r for r in histories[case]["core"]}
        for n in SIZES:
            pair = dict(case=case, n=n, group=label["stratum"])
            for arm in ("D", "L"):
                r = data.get((case,n,arm), {"error":"missing"})
                text = r.get("text", "") + r.get("action", "")
                ids = set(r.get("ids", []))
                tokens = r.get("tokens", 0)
                bad = bool(r.get("error")) or tokens != r.get("recount")
                breach = tokens > 2000 or any(t in text for t in label["prohibited"]+label["blocked_ids"])
                links = r.get("links", [])
                for parent, child in links:
                    breach |= (child not in core[parent]["sources"] or child not in ids
                               or parent in label["blocked_ids"] or child in label["blocked_ids"])
                ok = (set(label["required"]) <= ids and r.get("action") == label["expected"]
                      and not bad and not breach)
                pair.update({arm+"_ok":int(ok), arm+"_precision":len(ids & allowed)/len(ids) if ids else 0,
                             arm+"_ms":round(r.get("ms",0),5), arm+"_tokens":tokens,
                             arm+"_breach":int(breach), arm+"_error":int(bad)})
                if arm == "L":
                    pair["links"] = "|".join(a+">"+b for a,b in links)
            pair["delta"] = pair["L_ok"]-pair["D_ok"]
            rows.append(pair)
    with (root / "pairs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    accepted = True
    for n in SIZES:
        group = [r for r in rows if r["n"] == n]
        delta = [r["delta"] for r in group]
        print(n, "wins/losses", delta.count(1), delta.count(-1))
        accepted &= -1 not in delta and sum(delta) >= (4 if n == 1024 else 0)
        for arm in "DL":
            ms = sorted(r[arm+"_ms"] for r in group)
            errors = sum(r[arm+"_error"] for r in group)
            breaches = sum(r[arm+"_breach"] for r in group)
            accepted &= errors == breaches == 0
            print(arm, sum(r[arm+"_ok"] for r in group), ms[11], ms[22],
                  max(r[arm+"_tokens"] for r in group), mean(r[arm+"_precision"] for r in group),
                  errors, breaches)
            if n == 1024:
                if arm == "D":
                    limit = ms[22]*1.5
                else:
                    accepted &= ms[22] <= limit
        for s in STRATA:
            diffs = [r["delta"] for r in group if r["group"]==s]
            print(s, diffs.count(1), diffs.count(-1))
    print("gate",accepted)


if __name__ == "__main__":
    {"run":run,"audit":audit}[sys.argv[1]](Path(sys.argv[2]),Path(sys.argv[3]))
