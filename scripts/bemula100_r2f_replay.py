"""Replay fixed R2-F decisions with independent parent and fragment guards."""
from pathlib import Path
import re
import sys

from scripts.bemula100_r2f_score import (
    LOCK, PACKETS, digest, groups, measure, mixed, read, units,
)

ARCHIVE = "8a412cf769f6377034c3d6c980f7189287aeb30be7d690149ed1122c6f6107c5"


def fragile(text):
    words = re.findall(r"\w+", text.lower())
    return len(words) < 3 or words[0] == "or"


def policy(parents, children, scores, guard, veto):
    protected = {k for k, *_, t in children if guard and fragile(t)}
    result = []
    for k, i, a, b, t in children:
        parent = scores[parents[k][-1]] >= .5
        child = scores[t] >= .5
        decision = parent if k in protected else child and (parent or not veto)
        # Bind the decision to this occurrence, including repeated text.
        result.append((k, i, a, b, decision))
    return result


def replay(packet, annotations, scores):
    labels = groups(packet, annotations)
    parents, children = units(packet, False), units(packet, True)
    for cohort in (True, False):
        ids = {k for k, _, a, b, _ in parents if mixed(labels[k], a, b) == cohort}
        if not ids:
            continue
        base = [p for p in parents if p[0] in ids]
        fine = [p for p in children if p[0] in ids]
        original = measure(base, labels, scores)[1:]
        print("mixed" if cohort else "controls", len(ids), "original", *map(len, original))
        for name, guard, veto in (("split", False, False), ("guard", True, False),
                                  ("veto", False, True), ("both", True, True)):
            arm = policy(parents, fine, scores, guard, veto)
            errors = measure(arm, labels, {True: 1, False: 0})[1:]
            for kind, old, new in zip(("miss", "damage"), original, errors):
                print(name, kind, len(new), "fixed", len(old-new), "new", len(new-old),
                      "parents", sorted({k for k, _, _ in new-old}))


def main(root, frozen, predictions):
    if digest(frozen) != LOCK or digest(predictions) != ARCHIVE:
        raise ValueError("review or prediction drift")
    for case, expected in PACKETS.items():
        packet = read(root / (case + ".json"))
        if digest(packet) != expected:
            raise ValueError("packet drift")
        print("profile", case)
        replay(packet, frozen[case]["labels"], predictions["cases"][case])


if __name__ == "__main__":
    main(Path(sys.argv[1]), read(Path(sys.argv[2])), read(Path(sys.argv[3])))
