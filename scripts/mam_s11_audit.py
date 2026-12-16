"""Historical audit only. No new reader or changes to S0 labels."""
from scripts.mam_s0_run import data, digest, metrics, read, replay
from scripts.mam_s1_dev import S0


def main():
    report = read("audit.json")
    if digest(report) != S0:
        raise ValueError("archive drift")
    case, parents = next(data())
    mixed = {k for k, *_, labels in parents if {"KEEP", "REMOVE"} <= {r[2] for r in labels}}
    controls = set(range(len(parents))) - mixed
    scores = {}
    errors = {}
    for arm in "AC":
        scores[arm] = {tuple(p[:4]): p[4] for p in report[case][arm]}
        chosen = {p for p, score in scores[arm].items() if score >= .5}
        if arm == "C" and replay(scores[arm], chosen) != chosen:
            raise ValueError("retirement mismatch")
        errors[arm] = [metrics(parents, scores[arm], chosen, ids) for ids in (mixed, controls)]
    miss, damage, blocked = errors["C"][0]
    extra = errors["C"][1][1] - errors["A"][1][1]
    if (len(mixed), len(blocked), len(miss), len(damage), len(extra)) != (13, 0, 6, 2, 1):
        raise ValueError("population drift")
    print("S11 verified", case, len(mixed), "separated, exact ledger replay")
    for k, a, b in sorted(miss | damage | extra):
        _, i, start, end, text, labels = parents[k]
        gold, = [v for x, y, v in labels if (x, y) == (a, b)]
        score = scores["C"][k, i, a, b]
        print("S11 row", f"{k}/{i}/{a}/{b}", gold, round(score, 6),
              "A", round(scores["A"][k, i, start, end], 6),
              repr(text[start:a] + "[" + text[a:b] + "]" + text[b:end]))


if __name__ == "__main__":
    main()
