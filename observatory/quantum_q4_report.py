"""Print Q4 comparisons from the full precision CSV."""
import csv
import sys
from collections import defaultdict
from statistics import mean

ARMS = "marginal local uniform blind graph uniform25 blind25 graph25".split()
LEVELS = ("low", "medium", "high")


def report(path):
    groups = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({tuple(list(r.values())[:6]) for r in rows}) == 4320
    for r in rows:
        seed, k = int(r["seed"]), int(r["feasible"])
        cell = tuple(r[x] for x in ("n", "density", "budget", "length", "stress"))
        band = next(i for i, limit in enumerate((16, 64, 256, 1024)) if k <= limit)
        keys = [("all",), cell, cell[:2], ("band", band)]
        keys.extend((x, r[x]) for x in ("budget", "length", "stress"))
        for key in keys:
            groups[key][seed].append([float(r[a])*100 for a in ARMS])

    wins = set()
    for key, seeds in groups.items():
        passed = True
        show = len(key) < 5 or key == ("7", "medium", "2000", "long", "1")
        for part in (0, 1):
            values = [list(map(mean, zip(*v))) for s, v in seeds.items()
                      if (s >= 2026122330) == part]
            if not values:
                passed = False
                continue
            avg = list(map(mean, zip(*values)))
            counts = [sum(v[4] > v[i]+1e-10 for v in values) for i in range(4)]
            passed &= len(values) == 30 and avg[4]-max(avg[:4]) >= 2 and min(counts) >= 20
            if show:
                print(key, part, len(values), *[round(x, 3) for x in avg], counts)
        if passed:
            wins.add(key)
    print("Passing cells", sorted(k for k in wins if len(k) == 5))
    for n in ("7", "10"):
        for i in (1, 2):
            previous = groups[n, LEVELS[i-1]]
            crosses = all(mean(v[4]-v[0] for s, cases in previous.items()
                               if (s >= 2026122330) == p for v in cases) <= 0 for p in (0, 1))
            print(n, LEVELS[i], crosses and all((n, d) in wins for d in LEVELS[i:]))


if __name__ == "__main__":
    report(sys.argv[1])
