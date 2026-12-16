"""Only after a validated synthetic pass. Compare S1 to frozen S0."""
import json
from pathlib import Path
from scripts.mam_s0_run import data, digest, metrics, read, replay
from scripts.mam_s0_baseline import reader, HYPOTHESES
from scripts.mam_s1 import ask, batches, spans, evaluate, manifest, suite

S0 = "46d47fee24e71af32fbc9e6cac200eb5aa97f7b7596d2bee6d74d747238461fe"


def check(report):
    if report["manifest"] != manifest() or not evaluate(
            list(suite()), report["answers"], report["extracts"])[1]:
        raise ValueError("synthetic validation required")


def run():
    check(read("validation.json"))
    reference = read("audit.json")
    if digest(reference) != S0:
        raise ValueError("S0 drift")
    predict = reader()
    result, passed = {}, True
    for case, parents in data():
        texts = [t[a:b] for _, _, a, b, t, _ in parents]
        rows = ask(batches(texts), 4096)
        parts = []
        for j, (_, finish, answer) in enumerate(rows):
            chunk = parents[j*6:j*6+6]
            groups = json.loads(answer)
            if finish != "stop" or not isinstance(groups, list):
                raise ValueError("invalid extraction")
            for (k, i, a, b, text, _), group in zip(chunk, groups, strict=True):
                parts.extend((k, i, a+x, a+y) for x, y in spans(text[a:b], group))
        def excerpt(p):
            k, _, x, y = p
            return parents[k][4][x:y]
        scores = predict(sorted({excerpt(p) for p in parts}), HYPOTHESES[case])
        selected = {p for p in parts if scores[excerpt(p)] >= .5}
        removed = replay(parts, selected)
        if removed != selected:
            raise ValueError("retirement mismatch")
        mixed = {k for k, *_, labels in parents if {"KEEP", "REMOVE"} <= {r[2] for r in labels}}
        base = reference[case]["A"]
        for tag, ids in (("mixed", mixed), ("control", set(range(len(parents))) - mixed)):
            if not ids:
                continue
            old = metrics(parents, [tuple(p[:4]) for p in base],
                          {tuple(p[:4]) for p in base if p[4] >= .5}, ids)
            misses, damage, blocked = metrics(parents, parts, removed, ids)
            fresh = [len(misses-old[0]), len(damage-old[1])]
            print("S1", case, tag, len(ids), "miss/damage/blocked",
                  len(misses), len(damage), len(blocked), "new", fresh, flush=True)
            if (tag == "control" and any(fresh)) or (tag == "mixed" and
                    (blocked or len(misses)+len(damage) >= 8 or len(damage) > 2)):
                passed = False
        result[case] = [[*p, scores[excerpt(p)]] for p in parts]
    Path("s1.json").write_text(json.dumps(result, allow_nan=False))
    print("S1 DEV", "NEEDS FRESH DEV" if passed else "REJECT", digest(result))


if __name__ == "__main__":
    run()
