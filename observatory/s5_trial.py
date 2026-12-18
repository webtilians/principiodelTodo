"""Execute the frozen S5 schedule once. Labels are never read here."""
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from observatory.adaptive_context_s1 import checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Record, _visible
from observatory.s1_trial import digest
from observatory.s3b_links import linked
from observatory.s4_arms import project_rag
from observatory.s5_arms import ARMS, attempt, hybrid, memory_store, raw_records, resolve
from observatory.s5_histories import CONDITIONS, RAW_LAYERS, counts, generate, rows_for
from observatory.s5_reader import read

ORDER = 5181226
WARMUP = "public-warmup-S5"
POTION = ("models--minishlab--potion-multilingual-128M/snapshots/"
          "73908c3438cf03b6a01bcb9611d62b23d0726f08")
RANKER_FILES = ("config.json", "model.safetensors", "tokenizer.json", "pieces.txt", "scores.f32")


def snapshot(case, history, condition):
    rows = [Record(**r) for r in rows_for(history, condition)]
    raw = {r.id for r in _visible(rows, case, history["cutoff"]).values()
           if not r.sources and r.layer in RAW_LAYERS}
    if len(raw) != counts(condition, history["target_core"])[0]:
        raise ValueError("incorrect volume")
    return rows, raw


def save_ranker(folder, cache):
    """`infinito3.semantic.save` from the pinned local snapshot instead of a download."""
    import numpy as np
    from model2vec import StaticModel

    folder = Path(folder)
    StaticModel.from_pretrained(str(Path(cache) / POTION), quantize_to="int8").save_pretrained(
        str(folder))
    vocab = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    (folder / "pieces.txt").write_text("\n".join(piece for piece, _ in vocab), encoding="utf-8")
    np.array([score for _, score in vocab], dtype=np.float32).tofile(folder / "scores.f32")


def ranker(folder):
    from src.infinito3.semantic import MeaningRanker

    found = MeaningRanker(str(folder))
    found.warm()
    return found


def execute(cases, path, count, encode, meaning, order=ORDER):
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
                start = time.perf_counter()
                store = memory_store(rows, case, h["cutoff"])
                store_ms = (time.perf_counter() - start) * 1000
                try:
                    for arm in arms:
                        start = time.perf_counter()
                        try:
                            packet, links = attempt(arm, rows, account=case, cutoff=h["cutoff"],
                                                    query=h["query"], count=count, encode=encode,
                                                    database=db, memory=(store, meaning))
                            answer = read(packet)
                            elapsed = (time.perf_counter() - start) * 1000
                            result = dict(text=packet.rendered, action=answer["action"],
                                          ids=packet.ids, tokens=packet.tokens, links=links,
                                          raw_hits=len(raw.intersection(packet.ids)))
                        except Exception as exc:
                            elapsed = (time.perf_counter() - start) * 1000
                            result = dict(error=repr(exc))
                        result.update(case=case, condition=condition, arm=arm, ms=elapsed,
                                      write_ms=write_ms, store_ms=store_ms)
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
        checkpoint(db, rows, case, h["cutoff"], save=True)
        store = memory_store(rows, case, h["cutoff"])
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
    execute(cases, root / "runs.jsonl", count, encode, meaning)


def compare(cases, runs, path, count, encode):
    """Untimed. On every snapshot: fast P = S4 P, H = reference H, H without links
    = P when a project is resolved, fast D/L = S2 D / S3-B L."""
    differ = total = 0
    with path.open("x", encoding="utf8") as out:
        for case, h in sorted(cases.items()):
            for condition in CONDITIONS:
                rows, _ = snapshot(case, h, condition)
                resolved = bool(resolve(raw_records(rows, case, h["cutoff"]), h["query"]))
                with tempfile.TemporaryDirectory() as tmp:
                    db = Path(tmp) / "work.sqlite"
                    checkpoint(db, rows, case, h["cutoff"], save=True)
                    opts = dict(account=case, cutoff=h["cutoff"], query=h["query"],
                                count=count, encode=encode)
                    slow = {"P": ("P", (project_rag(rows, **opts), [])),
                            "H": ("H", hybrid(rows, database=db, quick=False, **opts)),
                            "D": ("D", (retrieve(rows, arm="D", database=db, **opts), [])),
                            "L": ("L", linked(rows, database=db, **opts))}
                    if resolved:
                        slow["H0"] = ("P", hybrid(rows, database=db, links=False, **opts))
                for name, (arm, (packet, links)) in slow.items():
                    r = runs.get((case, condition, arm), {})
                    same = (r.get("text") == packet.rendered
                            and r.get("ids") == list(packet.ids)
                            and r.get("tokens") == packet.tokens
                            and r.get("links") == [list(x) for x in links])
                    total += 1
                    differ += not same
                    print(json.dumps(dict(case=case, condition=condition, arm=name,
                                          resolved=int(resolved), equal=int(same))),
                          file=out, flush=True)
    print("equality", total, "compared", differ, "differ", flush=True)
    return differ


def load(root):
    runs = {}
    for line in (root / "runs.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["condition"], r["arm"]
        if key in runs or key[1] not in CONDITIONS or key[2] not in ARMS:
            raise ValueError(("duplicate or unknown attempt", key))
        runs[key] = r
    return runs


def equality(root, manifest):
    cases = verify(root, manifest, 360)
    count, encode = local_models(Path(os.environ["S1_MODEL_CACHE"]))
    compare(cases, load(root), root / "equality.jsonl", count, encode)


def dev(root):
    """DEV only: execute everything, then check P = R without a match and every
    equality on every snapshot. No success is computed."""
    cases = json.loads((root / "histories.json").read_bytes())
    count, encode, meaning = models(os.environ["S5_RANKER"])
    execute(cases, root / "runs.jsonl", count, encode, meaning)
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
    if compare(cases, runs, root / "equality.jsonl", count, encode):
        raise AssertionError("an equality check failed")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "equality":
        equality(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "ranker":
        save_ranker(Path(sys.argv[2]), os.environ["S1_MODEL_CACHE"])
    else:
        dev(Path(sys.argv[2]))
