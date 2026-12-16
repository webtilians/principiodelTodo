"""Paired representation and retirement audit. DEV research only."""
from pathlib import Path
import hashlib
import json
import sys
from scripts.mam_s0 import Claim, Ledger
from scripts.mam_s0_baseline import split, reader, HYPOTHESES

PACKETS = {
    "0054": "1dacd7cf70b9db6f64305d1ccf21f65393906da51fc780475a0d4fc25c554bd6",
    "0067": "9077b20e442ebafdc6d38a2726bcf7b1a715e2e72203a46b592d92cbe966b857",
    "0069": "9efbc9d1a65d382e338b9be639d8ec314e52f1526af7e4f170fb612666186ae0",
}



LOCK = "e39914de606771a9a54eaa16d6db5d9d8d6ffc6ed96fa3a3c2ccfaee0793f83e"


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def automatic(doc, a, b):
    # Split verbal clauses at their dependency subtree, never at gold offsets.
    points = {a, b}
    for t in doc:
        if t.dep_ in {"conj", "advcl", "ccomp", "relcl", "parataxis"} and t.pos_ in {"VERB", "AUX"}:
            x = a + t.left_edge.idx
            if a < x < b:
                points.add(x)
    limits = sorted(points)
    return list(zip(limits, limits[1:]))


def data():
    frozen = read("frozen/lock.json")
    if digest(frozen) != LOCK:
        raise ValueError("review drift")
    for case in ("0067", "0054", "0069"):
        packet = read("review/" + case + ".json")
        if digest(packet) != PACKETS[case]:
            raise ValueError("packet drift")
        rows = iter(frozen[case]["labels"])
        parents = []
        for k, (i, a, b) in enumerate(packet["spans"]):
            labels, cur = [], a
            while cur < b:
                j, x, y, label, _ = next(rows)
                if (i, cur) != (j, x) or not x < y <= b:
                    raise ValueError("partition drift")
                labels.append((x, y, label))
                cur = y
            parents.append((k, i, a, b, packet["turns"][i], labels))
        if list(rows):
            raise ValueError("extra labels")
        yield case, parents


def replay(parts, targets):
    claims = [Claim(f"{k}/{i}/{x}/{y}", str(i), x, y) for k, i, x, y in parts]
    first = Ledger(claims)
    for c, p in zip(claims, parts, strict=True):
        if p in targets:
            first.retract(c.key)
    saved = first.snapshot()
    visible = first.visible()
    for _ in range(5):
        restored = Ledger.rebuild(reversed(claims), saved)
        if restored.visible() != visible:
            raise ValueError("resurrection")
        saved = restored.snapshot()
    return {p for p, c in zip(parts, claims, strict=True) if c.key not in visible}


def metrics(parents, parts, removed, cohort):
    misses, damage, blocked = set(), set(), set()
    for k, i, x, y in parts:
        if k not in cohort:
            continue
        overlap = [(a, b, v) for a, b, v in parents[k][-1] if a < y and b > x]
        if {"KEEP", "REMOVE"} <= {v for _, _, v in overlap}:
            blocked.add(k)
        for a, b, v in overlap:
            if v == "KEEP" and (k, i, x, y) in removed:
                damage.add((k, a, b))
            if v == "REMOVE" and (k, i, x, y) not in removed:
                misses.add((k, a, b))
    return misses, damage, blocked


def layouts(parents, parse):
    arms = {arm: [] for arm in "ABCD"}
    for k, i, a, b, text, labels in parents:
        variants = [[(a, b)], split(text, a, b), [(x, y) for x, y, _ in labels],
                    automatic(parse(text[a:b]), a, b)]
        for arm, spans in zip(arms, variants, strict=True):
            cursor = a
            for x, y in spans:
                if x != cursor or not x < y <= b:
                    raise ValueError("gap")
                arms[arm].append((k, i, x, y))
                cursor = y
            if cursor != b:
                raise ValueError("tail")
    return arms


def run():
    import spacy
    parse = spacy.load("en_core_web_sm", disable=["ner"])
    predict = reader()
    audit, passes = {}, True
    for case, parents in data():
        arms = layouts(parents, parse)
        mixed = {k for k, *_, labels in parents if {"KEEP", "REMOVE"} <= {r[2] for r in labels}}
        def excerpt(p):
            k, _, x, y = p
            return parents[k][4][x:y]
        texts = sorted({excerpt(p) for parts in arms.values() for p in parts})
        scores = predict(texts, HYPOTHESES[case])
        audit[case] = {}
        for arm, parts in arms.items():
            selected = {p for p in parts if scores[excerpt(p)] >= .5}
            removed = replay(parts, selected) if arm in "CD" else selected
            if removed != selected:
                raise ValueError("retirement mismatch")
            audit[case][arm] = [[*p, scores[excerpt(p)]] for p in parts]
            for tag, ids in (("mixed", mixed), ("control", set(range(len(parents))) - mixed)):
                if not ids:
                    continue
                miss, damage, blocked = metrics(parents, parts, removed, ids)
                if arm == "A" and tag == "control":
                    baseline = miss, damage
                fresh = [len(miss-baseline[0]), len(damage-baseline[1])] if tag == "control" else []
                print("S0", case, arm, tag, len(ids), "miss/damage/blocked",
                      len(miss), len(damage), len(blocked), "new", fresh, flush=True)
                if arm == "D" and (any(fresh) or (tag == "mixed" and
                        (blocked or len(miss)+len(damage) >= 8 or len(damage) > 2))):
                    passes = False
    print("S0 candidate", "FRESH DEV REQUIRED" if passes else "REJECT", digest(audit))
    Path("audit.json").write_text(json.dumps(audit, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        rows = list(data())
        print("S0 lock", digest(rows), [(case, len(p)) for case, p in rows])
        if sum(len(p) for _, p in rows) != 693:
            raise ValueError("wrong count")
    else:
        run()
