"""Secondary R2-E.2 diagnostics. Count original spans and characterize vetoes."""
from collections import Counter
from pathlib import Path
import sys

from scripts.bemula100_r2e2 import CASES, audit, read, spans


def summary(packet, frozen):
    flags = []
    it = iter(frozen["labels"])
    for i, a, b in packet["spans"]:
        labels = set()
        while a < b:
            turn, start, end, label, _ = next(it)
            if turn != i or start != a or not a < end <= b:
                raise ValueError("bad partition")
            labels.add(label)
            a = end
        flags.append(labels)
    if list(it):
        raise ValueError("extra labels")
    return flags


def report(packets, lockfile, plans, checksum):
    lock = read(lockfile)
    audit(packets, lock, plans, checksum)
    for case, (slot, _, _) in CASES.items():
        p = read(packets / (case + ".json"))
        flags = summary(p, lock[case])
        print(case, "original spans", dict(Counter("+".join(sorted(s)) for s in flags)))
        trials = read(plans / str(slot) / "paired.json")
        vetoes = []
        for t in trials:
            initial, agreed = spans(t["initial"]), spans(t["agreed"])
            if agreed != initial & spans(t["audit"]):
                raise ValueError("bad intersection")
            vetoes.append(initial - agreed)
        persistent = set.intersection(*vetoes)
        for (i, a, b), labels in zip(p["spans"], flags, strict=True):
            if (i, a, b) in persistent:
                print(case, "persistent veto", i, a, b, "+".join(sorted(labels)))


if __name__ == "__main__":
    report(*(Path(v) for v in sys.argv[1:4]), sys.argv[4])
