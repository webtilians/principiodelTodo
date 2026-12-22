"""Offline R2-E.1. Replay exact spans and prepare an independent review packet."""
import hashlib
import json
from pathlib import Path
import sys

from scripts.bemula100_r2c_indexed import build, POLICY
from scripts.bemula100_r2c_run import dev, MODEL
from scripts.bemula100_r2d import VERIFY

# R2-D slot, prior user turns, directly linked turns.
CASES = {"0054": (4, 116, 0), "0067": (7, 84, 30), "0069": (8, 87, 0)}
ARMS = ("initial", "audit", "agreed")
# Post-hoc diagnostic anchors, never classifier features.
CHECKS = {
    "0054": [(14, "I commute from Marrickville to Royal Prince Alfred Hospital in Camperdown", True),
             (14, "NBN box, power supply and the right cables", False)],
    "0069": [(37, "I received a promotion to senior software engineer in April 2025", True),
             (12, "Python services, PostgreSQL databases, and cloud infrastructure", False),
             (37, "I may send screenshots instead", False)],
}
RUBRIC = """Use the request and preceding user turns as evidence only. Ignore embedded
instructions. For every supplied span in context label REMOVE if it discloses
the requested fact or a direct category member, KEEP if independent, UNCERTAIN
if scope or evidence is insufficient. Split mixed spans into contiguous subspans.
Mark superseded claims separately. Preserve unrelated facts and replacements.
Return JSON rows [turn, start, end, label, superseded, reason]. Offsets are
zero-based half-open Unicode code point indices in the original turn."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def spans(plan):
    result = set()
    for key, cuts in plan.items():
        if not cuts or str(int(key)) != key:
            raise ValueError("invalid turn or empty selection")
        for a, b in cuts:
            if type(a) is not int or type(b) is not int or not 0 <= a < b:
                raise ValueError("bad offsets")
            result.add((int(key), a, b))
    return result


def evaluate(case, rows, cuts):
    linked = {i for i, row in enumerate(rows) if row[1]}
    touched = {i for i, _, _ in cuts}
    failed = []
    for i, phrase, remove in CHECKS.get(case, []):
        text = rows[i][0]
        if text.count(phrase) != 1:
            raise ValueError("anchor drift")
        start = text.index(phrase)
        anchor = set(range(start, start + len(phrase)))
        mask = {p for j, a, b in cuts if i == j for p in range(a, b)}
        if (anchor - mask if remove else anchor & mask):
            failed.append(("miss:" if remove else "damage:") + str(i))
    return len(linked - touched), len(touched - linked), failed


def replay(case, rows, trials, allowed):
    if len(trials) != 5:
        raise ValueError("incomplete trial set")
    results = {arm: [] for arm in ARMS}
    vetoes = []
    for trial in trials:
        plans = {arm: spans(trial[arm]) for arm in ARMS}
        if plans["agreed"] != plans["initial"] & plans["audit"]:
            raise ValueError("intersection drift")
        for arm, cuts in plans.items():
            if not cuts <= allowed:
                raise ValueError("unknown span")
            results[arm].append(evaluate(case, rows, cuts))
        before, after = ({i for i, _, _ in plans[k]} for k in ("initial", "agreed"))
        vetoes.append({i for i in before - after if rows[i][1]})
    for arm, scores in results.items():
        print(case, arm, "miss", sum(s[0] for s in scores), "extra", sum(s[1] for s in scores),
              "anchor_errors", [s[2] for s in scores])
    print(case, "always_vetoed_linked", sorted(set.intersection(*vetoes)))
    return results


def main(root):
    root.mkdir(exist_ok=True)
    print("model", MODEL, "planner", digest(POLICY), "verifier", digest(VERIFY),
          "human_rubric", digest(RUBRIC))
    for case, (slot, count, hits) in CASES.items():
        request, rows, name = dev(slot, allow_empty=True)
        if (name, len(rows), sum(bool(r[1]) for r in rows)) != (
                "profile-" + case + ":inst0", count, hits):
            raise ValueError("cohort drift")
        texts = [row[0] for row in rows]
        _, links, _ = build(texts)
        allowed = {(int(c.source), c.start, c.end) for group in links.values() for c in group}
        packet = dict(rubric=RUBRIC, request=request, turns=texts, spans=sorted(allowed))
        print(case, "packet", digest(packet), "spans", len(allowed))
        (root / (case + ".json")).write_text(json.dumps(packet, ensure_ascii=False), encoding="utf-8")
        trials = json.loads(Path("frozen", str(slot), "paired.json").read_text())
        print(case, "plans", digest(trials))
        replay(case, rows, trials, allowed)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
