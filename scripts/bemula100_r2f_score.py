"""Paired scoring on immutable intervals, with the original span as the cohort unit."""
from collections import defaultdict
import math
from pathlib import Path
import sys
from scripts.bemula100_r2e2 import PACKETS, digest, read
from scripts.bemula100_r2f_split import units
from scripts.bemula100_r2f_nli import MODEL, HYPOTHESES

LOCK = "e39914de606771a9a54eaa16d6db5d9d8d6ffc6ed96fa3a3c2ccfaee0793f83e"


def groups(packet, labels):
    it = iter(labels)
    result = []
    for i, a, b in packet["spans"]:
        group = []
        while a < b:
            j, start, end, label, _ = next(it)
            if (i, a) != (j, start) or not a < end <= b:
                raise ValueError("invalid coverage")
            group.append((start, end, label))
            a = end
        result.append(group)
    if list(it):
        raise ValueError("extra labels")
    return result


def mixed(labels, a, b):
    return {"KEEP", "REMOVE"} <= {v for x, y, v in labels if x < b and y > a}


def measure(parts, labels, scores):
    blocked, misses, damage = set(), set(), set()
    for k, _, a, b, text in parts:
        if mixed(labels[k], a, b):
            blocked.add(k)
        if scores is None:
            continue
        selected = scores[text] >= .5
        for x, y, v in labels[k]:
            if x < b and y > a:
                if v == "REMOVE" and not selected:
                    misses.add((k, x, y))
                if v == "KEEP" and selected:
                    damage.add((k, x, y))
    return blocked, misses, damage


def score(packet, annotations, scores):
    labels = groups(packet, annotations)
    old, new = units(packet, False), units(packet, True)
    if scores is not None:
        if (set(scores) != {p[-1] for p in old + new} or
                any(type(v) not in (int, float) or not math.isfinite(v)
                    or not 0 <= v <= 1 for v in scores.values())):
            raise ValueError("invalid predictions")
    cohorts = defaultdict(set)
    for k, _, a, b, _ in old:
        cohorts["mixed" if mixed(labels[k], a, b) else "control"].add(k)
    for name in sorted(cohorts, reverse=True):
        base, fine = [[p for p in arm if p[0] in cohorts[name]] for arm in (old, new)]
        before, after = [measure(parts, labels, scores) for parts in (base, fine)]
        print(name, "units", len(base), len(fine), "blocked", len(before[0]), sorted(after[0]))
        if scores is not None:
            for tag, left, right in zip(("miss", "damage"), before[1:], after[1:]):
                print(name, tag, len(left), len(right), "fixed", len(left-right),
                      "new", len(right-left), "new parents", sorted({k for k, _, _ in right-left}))


def main(root, frozen, predictions=None):
    if digest(frozen) != LOCK:
        raise ValueError("lock mismatch")
    if predictions is not None:
        if (predictions["model"] != MODEL or predictions["hypotheses"] != HYPOTHESES
                or set(predictions["cases"]) != set(PACKETS)):
            raise ValueError("model or request drift")
        print("revision", predictions["revision"], "predictions", digest(predictions))
    for case in ("0067", "0054", "0069"):
        packet = read(root / (case + ".json"))
        if digest(packet) != PACKETS[case]:
            raise ValueError("packet drift")
        print("profile", case)
        scores = predictions["cases"][case] if predictions is not None else None
        score(packet, frozen[case]["labels"], scores)


if __name__ == "__main__":
    main(Path(sys.argv[1]), read(Path(sys.argv[2])),
         read(Path(sys.argv[3])) if len(sys.argv) == 4 else None)
