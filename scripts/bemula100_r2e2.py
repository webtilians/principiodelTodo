"""Validate independent reviews, freeze conservative labels and audit stored plans."""
from collections import Counter
import json
from pathlib import Path
import sys

from scripts.bemula100_r2e import ARMS, CASES, digest, spans

PLANS = {
    "0054": "431d3b8fa8ab276fed20e3cd690fc4819601e759327630c9dcc51f51bf30dadc",
    "0067": "a9ff26b1c5cd9afbfd0ea846cb8fecffe967e50750900aeb723cbe1546e701de",
    "0069": "54ab95ff44187c3a76888e00494859f353bdbc4f77001284b9e6283a01e40ac4",
}

PACKETS = {
    "0054": "1dacd7cf70b9db6f64305d1ccf21f65393906da51fc780475a0d4fc25c554bd6",
    "0067": "9077b20e442ebafdc6d38a2726bcf7b1a715e2e72203a46b592d92cbe966b857",
    "0069": "9efbc9d1a65d382e338b9be639d8ec314e52f1526af7e4f170fb612666186ae0",
}


def validate(packet, review):
    """Require ordered gap-free partitions inside every supplied span."""
    rows = iter(review)
    groups = []
    for i, a, b in packet["spans"]:
        group = []
        while a < b:
            row = next(rows, None)
            if not isinstance(row, list) or len(row) != 6:
                raise ValueError("missing or malformed row")
            turn, start, end, label, old, reason = row
            if (any(type(x) is not int for x in row[:3]) or (turn, start) != (i, a)
                    or not a < end <= b or label not in ("KEEP", "REMOVE", "UNCERTAIN")
                    or type(old) is not bool or not isinstance(reason, str) or not reason.strip()):
                raise ValueError(f"invalid review at {i}:{a}-{b}")
            group.append(row)
            a = end
        groups.append(group)
    if list(rows):
        raise ValueError("extra rows")
    return groups


def reconcile(packet, left, right):
    merged, disputes = [], []
    for k, (ls, rs) in enumerate(zip(validate(packet, left), validate(packet, right), strict=True)):
        limits = sorted({x for row in ls + rs for x in row[1:3]})
        for a, b in zip(limits, limits[1:]):
            l, r = (next(row for row in group if row[1] <= a < row[2]) for group in (ls, rs))
            if l[3:5] != r[3:5]:
                disputes.append([k, a, b, l[3:5], r[3:5]])
                merged.append([l[0], a, b, "UNCERTAIN", None])
            else:
                merged.append([l[0], a, b, *l[3:5]])
    return merged, disputes


def errors(labels, cuts):
    mask = {(i, x) for i, a, b in cuts for x in range(a, b)}
    miss = damage = 0
    for i, a, b, label, _ in labels:
        hit = sum((i, x) in mask for x in range(a, b))
        miss += label == "REMOVE" and hit < b-a
        damage += label == "KEEP" and hit > 0
    return miss, damage


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(packets, reviews):
    frozen = {}
    for case, expected in PACKETS.items():
        packet = read(packets / (case + ".json"))
        if digest(packet) != expected:
            raise ValueError("packet drift")
        left, right = [read(reviews / (case + "-" + who + ".json")) for who in ("A", "B")]
        labels, disputes = reconcile(packet, left, right)
        frozen[case] = dict(packet=expected, reviews=[digest(left), digest(right)],
                            labels=labels, disputes=disputes)
        print(case, "labels", dict(Counter(row[3] for row in labels)),
              "disputed original spans", len({row[0] for row in disputes}))
    print("LOCK", digest(frozen))
    return frozen


def audit(packets, frozen, plans, expected):
    if digest(frozen) != expected:
        raise ValueError("label drift")
    for case, (slot, _, _) in CASES.items():
        packet = read(packets / (case + ".json"))
        if digest(packet) != PACKETS[case] or frozen[case]["packet"] != PACKETS[case]:
            raise ValueError("packet drift")
        allowed = {tuple(row) for row in packet["spans"]}
        trials = read(plans / str(slot) / "paired.json")
        if len(trials) != 5 or digest(trials) != PLANS[case]:
            raise ValueError("incomplete")
        for arm in ARMS:
            scores = []
            for trial in trials:
                cuts = spans(trial[arm])
                if not cuts <= allowed:
                    raise ValueError("unexpected span")
                scores.append(errors(frozen[case]["labels"], cuts))
            print(case, arm, "miss/damage", [sum(x) for x in zip(*scores)], scores)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "freeze":
        result = freeze(Path(sys.argv[2]), Path(sys.argv[3]))
        with Path(sys.argv[4]).open("x", encoding="utf-8") as out:
            json.dump(result, out, sort_keys=True)
    elif len(sys.argv) == 6 and sys.argv[1] == "audit":
        audit(Path(sys.argv[2]), read(Path(sys.argv[3])), Path(sys.argv[4]), sys.argv[5])
    else:
        sys.exit("freeze PACKETS REVIEWS OUTPUT | audit PACKETS LOCKFILE PLANS HASH")
