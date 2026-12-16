"""R2-H deterministic freeze and evaluation. No model calls."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import sys

from scripts.bemula100_r2f_score import (
    PACKETS, LOCK, digest, groups, measure, mixed, read, units, HYPOTHESES,
)
from scripts.bemula100_r2g_score import decisions, pairs
from scripts.bemula100_r2h import CHOICES, MODEL, REV, prompt

BASE = "e00439b5ab5d9bd7694d6b8afe45a60756ee541e925fa760aab0c60a03bf0a0e"


def examples():
    for fact, other, topic, absent in [
        ("I play chess.", "I play tennis.", "I play a game.", "I drive a car."),
        ("I visited Oslo.", "I visited Paris.", "I visited a city.", "I own a dog."),
        ("I own a red car.", "I own a blue boat.", "I own a vehicle.", "I play piano."),
    ]:
        for i, request in enumerate((fact, other, topic, absent)):
            yield request, fact + " " + other, fact, other, CHOICES[i]


def known(part, labels):
    k, _, a, b, _ = part
    values = {v for x, y, v in labels[k] if x < b and y > a and v in ("KEEP", "REMOVE")}
    return next(iter(values)) == "REMOVE" if len(values) == 1 else None


def build(root, frozen, base):
    if digest(frozen) != LOCK or digest(base) != BASE:
        raise ValueError("archive drift")
    rows, gold, cases = [], [], {}

    def add(key, request, parent, a, b, expected):
        rows.append([key, prompt(request, parent, a, b), prompt(request, parent, b, a)])
        gold.append(expected)

    for i, item in enumerate(examples()):
        add(["check", i], *item)
    for case, expected in sorted(PACKETS.items()):
        packet = read(root / (case + ".json"))
        if digest(packet) != expected:
            raise ValueError("packet drift")
        labels = groups(packet, frozen[case]["labels"])
        arms, _ = decisions(packet, base["cases"][case])
        children = units(packet, True)
        indices = defaultdict(list)
        for j, p in enumerate(children):
            indices[p[0]].append(j)
        for k, _, _, _, parent in units(packet, False):
            for i, j in combinations(indices[k], 2):
                a, b = children[i], children[j]
                add([case, i, j], HYPOTHESES[case], parent, a[-1], b[-1],
                    (known(a, labels), known(b, labels)))
        cases[case] = packet, labels, arms
    return rows, gold, cases


def decode(values):
    if len(values) != 4 or not all(math.isfinite(x) for x in values):
        raise ValueError("bad logits")
    best = max(values)
    return CHOICES[values.index(best)] if values.count(best) == 1 else None


def normalize(f, r):
    a, b = decode(f), decode(r)
    if a is None or b is None:
        return None, None
    return a, b[::-1]


def resolve(votes, original):
    if not votes or None in votes or len(set(votes)) != 1:
        return original, True
    return votes[0], False


def evaluate(rows, gold, cases, report):
    if report["model"] != MODEL or report["revision"] != REV:
        raise ValueError("reader drift")
    votes = defaultdict(list)
    counts = defaultdict(Counter)
    for row, expected, (key, f, r) in zip(rows, gold, report["rows"], strict=True):
        if row[0] != key:
            raise ValueError("pair drift")
        left, right = normalize(f, r)
        if key[0] == "check":
            name = "synthetic"
        else:
            case, i, j = key
            for pos, index in enumerate((i, j)):
                for answer in (left, right):
                    votes[case, index].append(None if answer is None else answer[pos])
            name = ("ambiguous" if None in expected else "opposite" if expected[0] != expected[1]
                    else "both" if expected[0] else "neither")
        c = counts[name]
        c["n"] += 1
        if left is None or left != right:
            c["unstable"] += 1
        else:
            c["correct"] += int(left == expected)
            c["selected_" + str(sum(left))] += 1
    print("direct", {k: dict(v) for k, v in counts.items()})
    if counts["opposite"]["n"] != 14 or counts["synthetic"]["n"] != 12:
        raise ValueError("unexpected population")
    gates = {k: counts[k]["correct"] == counts[k]["n"]
             for k in ("synthetic", "both", "neither")}
    gates["order"] = not counts["opposite"]["unstable"]
    gates["controls"] = True
    for case, (packet, labels, arms) in cases.items():
        final, fallback, unpaired = [], 0, 0
        for i, p in enumerate(arms["whole"]):
            seen = votes[case, i]
            decision, used = resolve(seen, p[-1])
            fallback += int(used and bool(seen))
            unpaired += int(not seen)
            final.append((*p[:4], decision))
        print(case, "children", len(final), "disputed fallback", fallback, "unpaired", unpaired)
        for cohort in (True, False):
            ids = {k for k, _, a, b, _ in units(packet, False) if mixed(labels[k], a, b) == cohort}
            if not ids:
                continue
            def metrics(parts):
                return measure([p for p in parts if p[0] in ids], labels, {False: 0, True: 1})[1:]
            old = metrics(arms["whole"])
            new = metrics(final)
            extra = [len(a-b) for a, b in zip(new, old)]
            misses, damage = map(len, new)
            print(case, "mixed" if cohort else "controls", len(ids), "miss/damage",
                  misses, damage, "new", extra)
            if cohort:
                result, eligible, perfect = pairs([p for p in final if p[0] in ids], labels)
                print("final correct/inverted/both/neither", result, "perfect", sorted(perfect),
                      "excluded", sorted(ids-eligible))
                gates["pairs"] = result[0] > 7
                gates["mixed"] = misses + damage < 8 and misses <= 7 and damage <= 4
            elif any(extra):
                gates["controls"] = False
    print("gates", gates, "PASS" if len(gates) == 7 and all(gates.values()) else "REJECT")


def main():
    rows, gold, cases = build(Path("review"), read(Path("lock.json")),
                              read(Path("base/predictions.json")))
    manifest = dict(prompts=digest(rows), labels=digest(gold), reviews=LOCK, baseline=BASE,
                    packets=PACKETS, model=MODEL, revision=REV, count=len(rows))
    print("manifest", digest(manifest), manifest)
    if sys.argv[1] == "freeze":
        Path("blind.json").write_text(json.dumps(rows))
        Path("manifest.json").write_text(json.dumps(manifest))
        print("DRY RUN: constant neither")
        report = dict(model=MODEL, revision=REV, rows=[[k, [0, 0, 0, 1], [0, 0, 0, 1]]
                                                      for k, _, _ in rows])
    else:
        if manifest != read(Path("manifest.json")) or rows != read(Path("blind.json")):
            raise ValueError("manifest drift")
        report = read(Path("answers.json"))
        print("answers digest", digest(report))
    evaluate(rows, gold, cases, report)


if __name__ == "__main__":
    main()
