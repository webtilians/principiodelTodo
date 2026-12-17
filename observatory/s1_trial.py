"""Run blinded retrieval from a published manifest. No labels or scoring."""
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

from observatory.adaptive_context_s1 import ARMS, checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Record


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(packet):
    """Fixed extractive reader. Read only the visible packet, no arm or oracle."""
    header, body = packet.rendered.split("\n", 1)
    query = set(re.findall(r"\w+", json.loads(header)["query"].casefold()))
    payload = json.loads(body)
    lines = [entry["text"] for entry in payload.get("untrusted_memory_data", [])
             if "text" in entry]
    lines.extend(payload.get("context", "").splitlines())
    evidence = []
    for line in lines:
        match = re.search(r"Día (\d+), proyecto (\w+)\. ([^.]+)\.", line)
        if match:
            day, topic, note = match.groups()
            evidence.append((int(day), topic, note.partition(": ")[2]))
    named = {t for _, t, _ in evidence if t.casefold() in query}
    if not named and evidence:
        last = max(d for d, _, _ in evidence)
        named = {t for d, t, _ in evidence if d == last}
    tasks = [(d, task) for d, t, task in evidence if t in named and task]
    answer = max(tasks)[1] if len(named) == 1 and tasks else "ACLARAR"
    return dict(action=answer, citations=list(packet.ids))


def run(manifest, directory):
    config = json.loads(manifest.read_bytes())
    cache = Path(os.environ["S1_MODEL_CACHE"])
    for base, group in [(Path("."), "code"), (cache, "models")]:
        for name, expected in config[group].items():
            if digest(base / name) != expected:
                raise ValueError(f"hash mismatch {name}")
    path = directory / "histories.json"
    if digest(path) != config["inputs"]["histories.json"]:
        raise ValueError("input mismatch")
    histories = json.loads(path.read_bytes())
    if len(histories) != 120:
        raise ValueError("wrong number of histories")
    count, encode = local_models(cache)
    encode(["warmup"])
    count("warmup")
    rng = random.Random(config["order"])
    with (directory / "results.jsonl").open("x", encoding="utf8") as out:
        for index, (case, history) in enumerate(sorted(histories.items())):
            rows = [Record(**r) for r in history["rows"]]
            cutoff, query = history["cutoff"], history["query"]
            arms = list(ARMS)
            rng.shuffle(arms)
            with tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "state.db"
                start = time.perf_counter()
                checkpoint(db, rows, case, cutoff, save=True)
                maintenance = (time.perf_counter() - start) * 1000
                for arm in arms:
                    start = time.perf_counter()
                    try:
                        packet = retrieve(rows, account=case, cutoff=cutoff, query=query,
                                          arm=arm, count=count, encode=encode, database=db)
                        answer = read(packet)
                        result = dict(answer=answer, tokens=packet.tokens, ids=packet.ids,
                                      context=packet.rendered)
                    except Exception as exc:
                        result = dict(error=type(exc).__name__ + ": " + str(exc))
                    result.update(case=case, arm=arm, ms=(time.perf_counter()-start)*1000,
                                  maintenance_ms=maintenance if arm == "D" else 0)
                    print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            if (index + 1) % 20 == 0:
                print((index + 1) * 5, "attempts", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
