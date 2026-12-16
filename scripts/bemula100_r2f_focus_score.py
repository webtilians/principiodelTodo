"""Evaluate only after CPU predictions are complete."""
from pathlib import Path
import sys
from scripts.bemula100_r2f_focus import MODES, premises
from scripts.bemula100_r2f_score import LOCK, PACKETS, digest, groups, measure, mixed, read, units


def main(root, frozen, predictions):
    if digest(frozen) != LOCK:
        raise ValueError("review drift")
    print("predictions", digest(predictions))
    for case, expected in PACKETS.items():
        packet = read(root / (case + ".json"))
        if digest(packet) != expected:
            raise ValueError("packet drift")
        labels = groups(packet, frozen[case]["labels"])
        scores = predictions["cases"][case]
        parents = units(packet, False)
        for cohort in (True, False):
            base = [p for p in parents if mixed(labels[p[0]], p[2], p[3]) == cohort]
            if not base:
                continue
            ids = {p[0] for p in base}
            print("focus", case, "mixed" if cohort else "control", len(ids))
            original = measure(base, labels, scores)[1:]
            for mode in MODES:
                arm = [p for p in premises(packet, mode) if p[0] in ids]
                errors = measure(arm, labels, scores)[1:]
                for tag, old, new in zip(("miss", "damage"), original, errors):
                    print(mode, tag, len(new), "fixed", len(old-new), "new", len(new-old),
                          "parents", sorted({k for k, _, _ in new-old}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), read(Path(sys.argv[2])), read(Path(sys.argv[3])))
