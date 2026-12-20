"""Evaluate the necessary (never sufficient) link and latency gates."""
import json
import sys
from pathlib import Path

from observatory.muse_associations import SEEDS, panel, score


def validate(records, model):
    startup, meta, *rows, summary = records
    if meta["model"] != model or [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Unexpected arm or missing repetitions")
    if summary["failures"] != sum("failed" in r for r in rows):
        raise ValueError("Failure count mismatch")
    for r in rows:
        if "failed" not in r:
            measured = score(r["raw"], panel(r["seed"])[1])
            if any(r[k] != v for k, v in measured.items()):
                raise ValueError("Score mismatch")
    return meta, rows, startup["options"]


def compare(reference, candidate):
    a, left, opts_a = validate(reference, "qwen")
    b, right, opts_b = validate(candidate, "muse")
    if any(a[k] != b[k] for k in ("base", "runtime", "options", "timeout", "code", "mode")):
        raise ValueError("Different protocols")
    if ["muse" if x == "qwen" else x for x in opts_a] != opts_b:
        raise ValueError("Different server options")
    if any("failed" in r for r in left + right):
        return {"decision": "stop", "reason": "incomplete repetitions"}
    quality = all(x["precision"] is not None and y["precision"] is not None
                  and y["precision"] > x["precision"] and y["recall"] >= x["recall"]
                  for x, y in zip(left, right))
    latency = max(r["seconds"] for r in right) <= max(r["seconds"] for r in left)
    return {"quality": quality, "latency": latency,
            "decision": "requires independent validation" if quality and latency else "stop"}


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(compare(data["qwen.all.log"], data["muse.all.log"])))
