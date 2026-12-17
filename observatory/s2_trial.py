"""Execute the frozen S2 schedule once without importing answer labels."""
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from observatory.adaptive_context_s1 import ARMS, checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Record, _visible
from observatory.s1_trial import digest, read

SIZES = (16, 32, 64, 128, 256, 512, 1024)


def snapshot(case, h, size):
    rows = [Record(**r) for r in h["core"] + h["noise"][:size - h["base"]]]
    raw = {r.id for r in _visible(rows, case, h["cutoff"]).values()
           if not r.sources and r.layer in {"original", "identity", "current", "topic"}}
    if len(raw) != size:
        raise ValueError("incorrect volume")
    return rows, raw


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
    jobs = [(k, n) for k in sorted(cases) for n in SIZES]
    assert len(jobs) == 252
    rng = random.Random(config["order"])
    rng.shuffle(jobs)
    count, encode = local_models(cache)
    encode(["warmup"])
    count("warmup")
    with (root / "runs.jsonl").open("x", encoding="utf8") as out:
        for i, (case, n) in enumerate(jobs, 1):
            h = cases[case]
            rows, raw = snapshot(case, h, n)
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
                        packet = retrieve(rows, account=case, cutoff=h["cutoff"],
                                          query=h["query"], arm=arm, count=count,
                                          encode=encode, database=db)
                        answer = read(packet)
                        elapsed = (time.perf_counter() - start) * 1000
                        result = dict(text=packet.rendered, action=answer["action"],
                                      ids=packet.ids, tokens=packet.tokens,
                                      raw_hits=len(raw.intersection(packet.ids)))
                    except Exception as exc:
                        elapsed = (time.perf_counter() - start) * 1000
                        result = dict(error=repr(exc))
                    result.update(case=case, n=n, arm=arm, ms=elapsed,
                                  write_ms=write_ms if arm == "D" else 0)
                    print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            if i % 12 == 0:
                print(i*5, "attempts", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
