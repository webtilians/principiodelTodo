"""Paired scoring of frozen target decisions and extractive evidence."""
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import sys

from scripts.bemula100_r2g import MODEL, evidence
from scripts.bemula100_r2f_score import (
    LOCK, PACKETS, digest, groups, measure, mixed, read, units,
)


def pairs(parts, labels):
    buckets = defaultdict(lambda: {"KEEP": [], "REMOVE": []})
    for k, _, a, b, decision in parts:
        known = {v for x, y, v in labels[k] if x < b and y > a
                 and v in ("KEEP", "REMOVE")}
        if len(known) == 1:
            buckets[k][known.pop()].append(decision)
    counts, eligible, perfect = Counter(), set(), set()
    for k, sides in buckets.items():
        results = [(r, s) for r, s in product(sides["REMOVE"], sides["KEEP"])]
        if results:
            eligible.add(k)
            counts.update(results)
            if all(r and not s for r, s in results):
                perfect.add(k)
    return [counts[p] for p in [(True, False), (False, True),
                                (True, True), (False, False)]], eligible, perfect


def decisions(packet, predictions):
    arms = defaultdict(list)
    spans = []
    for part, (key, margins, quote) in zip(units(packet, True), predictions, strict=True):
        if (list(part[:4]) != key or len(margins) != 3 or
                not all(math.isfinite(x) for x in margins)):
            raise ValueError("invalid row")
        whole, isolated, context = [x > 0 for x in margins]
        span = evidence(part[-1], quote, part[2]) if context else None
        if span:
            spans.append([key, span])
        for name, flag in (("whole", whole), ("isolated", isolated),
                           ("context", context), ("verified", span is not None)):
            arms[name].append((*part[:4], flag))
    return arms, spans


def score(packet, annotations, rows):
    labels = groups(packet, annotations)
    arms, spans = decisions(packet, rows)
    # Post-hoc diagnostic only: is there ordinal signal below zero?
    children = units(packet, True)
    for idx, mode in enumerate(("whole", "isolated", "context")):
        scores = [(*p[:4], row[1][idx]) for p, row in zip(children, rows)]
        by_parent = defaultdict(lambda: {"KEEP": [], "REMOVE": []})
        for k, _, a, b, margin in scores:
            known = {v for x, y, v in labels[k] if x < b and y > a and v in ("KEEP", "REMOVE")}
            if len(known) == 1:
                by_parent[k][known.pop()].append(margin)
        delta = [r-s for sides in by_parent.values()
                 for r, s in product(sides["REMOVE"], sides["KEEP"])]
        if delta:
            print(mode, "ordinal wins/ties/losses", sum(x > 0 for x in delta),
                  delta.count(0), sum(x < 0 for x in delta))
    for cohort in (True, False):
        ids = {k for k, _, a, b, _ in units(packet, False) if mixed(labels[k], a, b) == cohort}
        if not ids:
            continue
        print("cohort", "mixed" if cohort else "controls", len(ids))
        for name, parts in arms.items():
            selected = [p for p in parts if p[0] in ids]
            errors = measure(selected, labels, {False: 0, True: 1})[1:]
            if name == "whole":
                baseline = errors
            print(name, "yes", sum(p[-1] for p in selected), "of", len(selected),
                  "miss/damage", *map(len, errors), "new",
                  *[len(a-b) for a, b in zip(errors, baseline)])
            if cohort:
                counts, eligible, perfect = pairs(selected, labels)
                print(name, "pairs correct/inverted/both/neither", counts,
                      "perfect", sorted(perfect), "excluded", sorted(ids-eligible))
    return spans


def main(root, frozen, report):
    if (digest(frozen) != LOCK or report["model"] != MODEL or
            set(report["cases"]) != set(PACKETS)):
        raise ValueError("review or model drift")
    print("revision", report["revision"], "digest", digest(report))
    evidence_spans = {}
    for case, expected in PACKETS.items():
        packet = read(root / (case + ".json"))
        if digest(packet) != expected:
            raise ValueError("packet drift")
        print("case", case)
        evidence_spans[case] = score(packet, frozen[case]["labels"], report["cases"][case])
    Path("evidence.json").write_text(json.dumps(evidence_spans), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), read(Path(sys.argv[2])), read(Path(sys.argv[3])))
