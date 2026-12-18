"""Execute the frozen S6 schedule once. Labels are never read here.

A, M, R, P, D, L and H are S5's arms, unchanged. W is S5's `hybrid` reading the
write-time cache (`s6_cache`). Each job writes the checkpoint, M's store and W's
cache once, before the arms, each timed separately.
"""
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from observatory.adaptive_context_s1 import checkpoint, local_models
from observatory.s1_trial import digest
from observatory.s5_arms import ARMS as S5_ARMS
from observatory.s5_arms import attempt as s5_attempt
from observatory.s5_arms import END, MID, memory_store, raw_records, resolve
from observatory.s5_histories import CONDITIONS, generate
from observatory.s5_reader import read
from observatory.s5_trial import compare, ranker, snapshot
from observatory.s6_cache import cached_hybrid, entry_body, read_cache, write_cache

ORDER = 6181218
WARMUP = "public-warmup-S6"
ARMS = S5_ARMS + "W"
SAME = ("text", "ids", "tokens", "links")


def attempt(arm, rows, *, account, cutoff, query, count, encode, database, memory=None):
    """Return (packet, links, split). The split is W's only."""
    if arm == "W":
        return cached_hybrid(rows, account=account, cutoff=cutoff, query=query, count=count,
                             encode=encode, database=database)
    packet, links = s5_attempt(arm, rows, account=account, cutoff=cutoff, query=query,
                               count=count, encode=encode, database=database, memory=memory)
    return packet, links, None


def prepare(db, rows, case, cutoff, count, encode):
    """The job's three writes, in order, each timed."""
    start = time.perf_counter()
    checkpoint(db, rows, case, cutoff, save=True)
    write_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    store = memory_store(rows, case, cutoff)
    store_ms = (time.perf_counter() - start) * 1000
    costs, commit_ms, stored = write_cache(db, rows, case, cutoff, count=count, encode=encode)
    return store, dict(write_ms=write_ms, store_ms=store_ms, cache_ms=sum(costs) + commit_ms,
                       records=len(costs), per_record=[round(x, 5) for x in costs],
                       commit_ms=round(commit_ms, 5), bytes=sum(stored))


def execute(cases, root, count, encode, meaning, order=ORDER):
    jobs = [(k, c) for k in sorted(cases) for c in CONDITIONS]
    rng = random.Random(order)
    rng.shuffle(jobs)
    with (root / "runs.jsonl").open("x", encoding="utf8") as out, \
            (root / "writes.jsonl").open("x", encoding="utf8") as log:
        for i, (case, condition) in enumerate(jobs, 1):
            h = cases[case]
            rows, raw = snapshot(case, h, condition)
            arms = list(ARMS)
            rng.shuffle(arms)
            with tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "work.sqlite"
                store, writes = prepare(db, rows, case, h["cutoff"], count, encode)
                print(json.dumps(dict(case=case, condition=condition, **writes)), file=log,
                      flush=True)
                try:
                    for arm in arms:
                        start = time.perf_counter()
                        try:
                            packet, links, split = attempt(
                                arm, rows, account=case, cutoff=h["cutoff"], query=h["query"],
                                count=count, encode=encode, database=db, memory=(store, meaning))
                            answer = read(packet)
                            elapsed = (time.perf_counter() - start) * 1000
                            result = dict(text=packet.rendered, action=answer["action"],
                                          ids=packet.ids, tokens=packet.tokens, links=links,
                                          raw_hits=len(raw.intersection(packet.ids)))
                            if split:
                                result.update(split)
                        except Exception as exc:
                            elapsed = (time.perf_counter() - start) * 1000
                            result = dict(error=repr(exc))
                        result.update(case=case, condition=condition, arm=arm, ms=elapsed,
                                      write_ms=writes["write_ms"], store_ms=writes["store_ms"],
                                      cache_ms=writes["cache_ms"])
                        print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
                finally:
                    store.close()
            if i % 60 == 0:
                print(i * len(ARMS), "attempts", flush=True)


def models(folder):
    """Load the pinned models once and run every arm once on a public history."""
    count, encode = local_models(Path(os.environ["S1_MODEL_CACHE"]))
    encode(["warmup"])
    count("warmup")
    meaning = ranker(folder)
    case, h, _ = generate(WARMUP, "switch", "direct", "cancel")
    rows, _ = snapshot(case, h, "512-10")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "warm.sqlite"
        store, _ = prepare(db, rows, case, h["cutoff"], count, encode)
        for arm in ARMS:
            read(attempt(arm, rows, account=case, cutoff=h["cutoff"], query=h["query"],
                         count=count, encode=encode, database=db, memory=(store, meaning))[0])
        store.close()
    return count, encode, meaning


def verify(root, manifest, size):
    config = json.loads(manifest.read_bytes())
    cache = Path(os.environ["S1_MODEL_CACHE"])
    folder = Path(os.environ["S5_RANKER"])
    for base, group in [(Path("."), "code"), (cache, "models"), (folder, "ranker")]:
        for name, expected in config[group].items():
            if digest(base / name) != expected:
                raise ValueError(name)
    data = root / "histories.json"
    if digest(data) != config["inputs"][data.name]:
        raise ValueError("changed histories")
    cases = json.loads(data.read_bytes())
    if len(cases) != size or config["order"] != ORDER:
        raise ValueError("wrong schedule")
    return cases


def run(root, manifest):
    cases = verify(root, manifest, 360)
    count, encode, meaning = models(os.environ["S5_RANKER"])
    execute(cases, root, count, encode, meaning)


def load(root):
    runs = {}
    for line in (root / "runs.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["condition"], r["arm"]
        if key in runs or key[1] not in CONDITIONS or key[2] not in ARMS:
            raise ValueError(("duplicate or unknown attempt", key))
        runs[key] = r
    return runs


def load_writes(root):
    writes = {}
    for line in (root / "writes.jsonl").read_text(encoding="utf8").splitlines():
        w = json.loads(line)
        key = w["case"], w["condition"]
        if key in writes or key[1] not in CONDITIONS:
            raise ValueError(("duplicate or unknown job", key))
        writes[key] = w
    return writes


def w_differs(runs, keys):
    """Snapshots where W's packet, IDs, tokens or links differ from H's, or either
    is missing or failed."""
    found = []
    for key in keys:
        w, h = runs.get((*key, "W"), {}), runs.get((*key, "H"), {})
        if ("error" in w or "error" in h or not w or not h
                or any(w.get(f) != h.get(f) for f in SAME)):
            found.append(key)
    return found


def equality(root, manifest):
    """Untimed: S5's equality pass, unchanged, on every snapshot."""
    cases = verify(root, manifest, 360)
    count, encode = local_models(Path(os.environ["S1_MODEL_CACHE"]))
    compare(cases, load(root), root / "equality.jsonl", count, encode)


def exact_cache(cases, count, encode):
    """DEV: every cached vector equals, in bytes, its row in H's batch call, and
    every cached count equals a direct count. Returns the records checked."""
    import numpy as np

    checked = 0
    for case, h in sorted(cases.items()):
        for condition in CONDITIONS:
            rows, _ = snapshot(case, h, condition)
            raw = raw_records(rows, case, h["cutoff"])
            with tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "work.sqlite"
                write_cache(db, rows, case, h["cutoff"], count=count, encode=encode)
                vectors, sizes = read_cache(db, case)
            batch = np.asarray(encode([h["query"]] + [r.text for r in raw]))
            for k, r in enumerate(raw, 1):
                body = entry_body(r)
                if (vectors[r.text].tobytes() != batch[k].tobytes()
                        or sizes[body + MID] != count(body + MID)
                        or sizes[body + END] != count(body + END)):
                    raise AssertionError(("inexact cache", case, condition, r.id))
                checked += 1
    return checked


def dev(root):
    """DEV only: execute everything, then S5's checks, W = H on every snapshot and
    the cache's exactness. No success is computed."""
    cases = json.loads((root / "histories.json").read_bytes())
    count, encode, meaning = models(os.environ["S5_RANKER"])
    execute(cases, root, count, encode, meaning)
    runs = load(root)
    unmatched = 0
    for case, h in sorted(cases.items()):
        for condition in CONDITIONS:
            rows, _ = snapshot(case, h, condition)
            if resolve(raw_records(rows, case, h["cutoff"]), h["query"]):
                continue
            unmatched += 1
            r, p = runs[case, condition, "R"], runs[case, condition, "P"]
            if p["text"] != r["text"] or p["ids"] != r["ids"]:
                raise AssertionError(("P differs from R without a match", case, condition))
    print("P/R equality without a match", unmatched, "snapshots", flush=True)
    keys = [(k, c) for k in sorted(cases) for c in CONDITIONS]
    differ = w_differs(runs, keys)
    print("W = H on", len(keys) - len(differ), "of", len(keys), "snapshots", flush=True)
    print("exact cache records", exact_cache(cases, count, encode), flush=True)
    if differ:
        raise AssertionError(("W differs from H", differ[:5]))
    if compare(cases, runs, root / "equality.jsonl", count, encode):
        raise AssertionError("an equality check failed")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "equality":
        equality(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        dev(Path(sys.argv[2]))
