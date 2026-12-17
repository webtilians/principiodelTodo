"""Execute the frozen S3-C schedule once. Labels are never read here."""
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from observatory.adaptive_context_s1 import checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Record, _visible
from observatory.s1_trial import digest, read
from observatory.s3c_arms import ARMS, attempt, ranked
from observatory.s3c_histories import CONDITIONS, RAW_LAYERS, counts, rows_for

ORDER = 6021317


def snapshot(case, history, condition):
    rows = [Record(**r) for r in rows_for(history, condition)]
    raw = {r.id for r in _visible(rows, case, history["cutoff"]).values()
           if not r.sources and r.layer in RAW_LAYERS}
    if len(raw) != counts(condition)[0]:
        raise ValueError("incorrect volume")
    return rows, raw


def execute(cases, path, count, encode, order=ORDER):
    jobs = [(k, c) for k in sorted(cases) for c in CONDITIONS]
    rng = random.Random(order)
    rng.shuffle(jobs)
    with path.open("x", encoding="utf8") as out:
        for i, (case, condition) in enumerate(jobs, 1):
            h = cases[case]
            rows, raw = snapshot(case, h, condition)
            arms = list(ARMS)
            rng.shuffle(arms)
            with tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "work.sqlite"
                start = time.perf_counter()
                checkpoint(db, rows, case, h["cutoff"], save=True)
                write_ms = (time.perf_counter() - start) * 1000
                for arm in arms:
                    start = time.perf_counter()
                    try:
                        packet, links = attempt(arm, rows, account=case, cutoff=h["cutoff"],
                                                query=h["query"], count=count,
                                                encode=encode, database=db)
                        answer = read(packet)
                        elapsed = (time.perf_counter() - start) * 1000
                        result = dict(text=packet.rendered, action=answer["action"],
                                      ids=packet.ids, tokens=packet.tokens, links=links,
                                      raw_hits=len(raw.intersection(packet.ids)))
                    except Exception as exc:
                        elapsed = (time.perf_counter() - start) * 1000
                        result = dict(error=repr(exc))
                    result.update(case=case, condition=condition, arm=arm, ms=elapsed,
                                  write_ms=write_ms)
                    print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            if i % 24 == 0:
                print(i * len(ARMS), "attempts", flush=True)


def models():
    count, encode = local_models(Path(os.environ["S1_MODEL_CACHE"]))
    encode(["warmup"])
    count("warmup")
    return count, encode


def run(root, manifest):
    config = json.loads(manifest.read_bytes())
    cache = Path(os.environ["S1_MODEL_CACHE"])
    for base, group in [(Path("."), "code"), (cache, "models")]:
        for name, expected in config[group].items():
            if digest(base / name) != expected:
                raise ValueError(name)
    data = root / "histories.json"
    if digest(data) != config["inputs"][data.name]:
        raise ValueError("changed histories")
    cases = json.loads(data.read_bytes())
    if len(cases) != 96 or config["order"] != ORDER:
        raise ValueError("wrong schedule")
    count, encode = models()
    execute(cases, root / "runs.jsonl", count, encode)


def dev(root):
    """DEV only: run everything and check E with both changes off equals D."""
    cases = json.loads((root / "histories.json").read_bytes())
    count, encode = models()
    for case, h in sorted(cases.items()):
        for condition in CONDITIONS:
            rows, _ = snapshot(case, h, condition)
            with tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "work.sqlite"
                checkpoint(db, rows, case, h["cutoff"], save=True)
                opts = dict(account=case, cutoff=h["cutoff"], query=h["query"],
                            count=count, encode=encode, database=db)
                if ranked(rows, rank=False, drop_map=False, **opts) != retrieve(rows, arm="D", **opts):
                    raise AssertionError(("E differs from D with changes off", case, condition))
    print("E/D equivalence", len(cases) * len(CONDITIONS), "snapshots")
    execute(cases, root / "runs.jsonl", count, encode)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        dev(Path(sys.argv[2]))
