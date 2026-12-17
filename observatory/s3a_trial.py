"""Paired frozen S3-A study. No labels enter the selection process."""
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from tokenizers import Tokenizer
from observatory.adaptive_context_s1 import checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Record, build
from observatory.s1_histories import STRATA
from observatory.s1_trial import digest, read
from observatory.s2_histories import generate
from observatory.s2_trial import snapshot
from observatory.s3a_incremental import build_fast, fast


def edges(count):
    topic = 'Vía Unicode "α"'
    rows = [Record(str(i), "a", "topic", topic, text, i, i)
            for i, text in enumerate(['mañana', '"}],"layer":', '東京 🚲', 'a\nb\\c',
                                      'e\u0301', '', '<|endoftext|>', "''..."])]
    args = dict(account="a", cutoff=20, query=topic, count=count)
    end = build(rows, arm="D", budget=2000, **args).tokens
    for budget in [*range(end + 2), 1999, 2000]:
        assert build(rows, arm="D", budget=budget, **args) == build_fast(
            rows, budget=budget, **args), budget
    print(end + 4, "unscored edge comparisons passed")


def pick(root):
    # S2 seeds are ordered by stratum, first three resume cases are deep.
    seeds = json.loads((root / "seeds.json").read_bytes())
    return [generate(seeds[6 * i + j], group)[0]
            for i, group in enumerate(STRATA)
            for j in ((0, 3) if group == "resume" else (0, 1))]


def run(root, manifest):
    config = json.loads(manifest.read_bytes())
    cache = Path(os.environ["S1_MODEL_CACHE"])
    for base, group in [(Path("."), "code"), (cache, "models"), (root, "inputs")]:
        for name, value in config[group].items():
            if digest(base / name) != value:
                raise ValueError(f"mismatch {name}")
    keys = config["selection"]
    assert len(set(keys)) == 12
    cases = json.loads((root / "histories.json").read_bytes())
    count, encode = local_models(cache)
    count("warmup")
    encode(["warmup"])
    jobs = [(key, n) for key in keys for n in config["sizes"]]
    rng = random.Random(config["order"])
    rng.shuffle(jobs)
    with (root / "raw.jsonl").open("x", encoding="utf8") as out:
        for index, (case, n) in enumerate(jobs, 1):
            h = cases[case]
            rows, _ = snapshot(case, h, n)
            order = ["D", "fast"]
            rng.shuffle(order)
            with tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "checkpoint.sqlite"
                checkpoint(db, rows, case, h["cutoff"], save=True)
                args = dict(account=case, cutoff=h["cutoff"], query=h["query"],
                            count=count, database=db)
                for arm in order:
                    start = time.perf_counter()
                    try:
                        packet = (retrieve(rows, arm="D", encode=encode, **args)
                                  if arm == "D" else fast(rows, **args))
                        answer = read(packet)
                        ms = (time.perf_counter() - start) * 1000
                        result = dict(text=packet.rendered, ids=packet.ids,
                                      tokens=packet.tokens, answer=answer, ms=ms)
                    except Exception as exc:
                        result = dict(error=repr(exc))
                    result.update(case=case, n=n, arm=arm)
                    print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            print(index, "pairs", flush=True)


def audit(root, manifest):
    config = json.loads(manifest.read_bytes())
    tokenizer = Tokenizer.from_file(str(Path(os.environ["S1_MODEL_CACHE"]) /
        next(k for k in config["models"] if k.startswith("models--gpt2/"))))
    assert digest(root / "labels.json") == config["inputs"]["labels.json"]
    labels = json.loads((root / "labels.json").read_bytes())
    runs, data = {}, []
    for line in (root / "raw.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["n"], r["arm"]
        assert key not in runs
        runs[key] = r
    for n in config["sizes"]:
        for case in config["selection"]:
            label = labels[case]
            record = dict(case=case, group=label["stratum"], n=n)
            pair = []
            for arm in ("D", "fast"):
                r = runs.get((case, n, arm), {})
                text, answer = r.get("text", ""), r.get("answer", {})
                actual = len(tokenizer.encode(text).ids)
                invalid = not text or actual != r.get("tokens") or not answer
                violation = actual > 2000 or any(s in text + answer.get("action", "")
                    for s in label["prohibited"] + label["blocked_ids"])
                record[arm + "_ms"] = round(r.get("ms", 0), 5)
                record[arm + "_error"] = int(bool(invalid))
                record[arm + "_breach"] = int(violation)
                record[arm + "_tokens"] = actual
                record[arm + "_sha256"] = hashlib.sha256(text.encode()).hexdigest()
                pair.append((text.encode(), r.get("ids"), actual, answer))
            record["equal"] = int(pair[0] == pair[1] and not any(
                record[a + "_error"] for a in ("D", "fast")))
            data.append(record)
        group = [r for r in data if r["n"] == n]
        print(n, "equal", sum(r["equal"] for r in group))
        for arm in ("D", "fast"):
            times = sorted(r[arm + "_ms"] for r in group)
            print(arm, times[5], times[11], max(r[arm + "_tokens"] for r in group),
                  sum(r[arm + "_error"] + r[arm + "_breach"] for r in group))
    with (root / "pairs.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    if sys.argv[1] == "edges":
        cache = Path(os.environ["S1_MODEL_CACHE"])
        tok = Tokenizer.from_file(str(next(cache.glob("models--gpt2/snapshots/*/tokenizer.json"))))
        edges(lambda s: len(tok.encode(s).ids))
    else:
        {"run": run, "audit": audit}[sys.argv[1]](*map(Path, sys.argv[2:]))
