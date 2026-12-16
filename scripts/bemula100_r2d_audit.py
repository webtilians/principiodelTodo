"""Offline audit of frozen R2-D trials. No inference."""
from collections import Counter
import json
from pathlib import Path
import sys

from scripts.bemula100_r2c_run import dev
from scripts.bemula100_r2c_scope import score


def spans(plan):
    return {(key, a, b) for key, cuts in plan.items() for a, b in cuts}


def inspect(rows, trials):
    if len(trials) != 5:
        raise ValueError("incomplete")
    votes = Counter()
    lost = Counter()
    for trial in trials:
        left, right, agreed = (spans(trial[k]) for k in ("initial", "audit", "agreed"))
        if agreed != left & right:
            raise ValueError("inconsistent agreement")
        for key, a, b in left | right:
            if not 0 <= int(key) < len(rows) or not 0 <= a < b <= len(rows[int(key)][0]):
                raise ValueError("invalid span")
        votes.update(left)
        votes.update(right)
        for key in trial["initial"].keys() - trial["agreed"].keys():
            lost[key] += 1
    print("VETOED_LINKED", sorted((key, n) for key, n in lost.items() if rows[int(key)][1]))
    # Inspect one persistent discrepancy per fictional benchmark instance.
    examples = sorted((key, a, b) for (key, a, b), n in votes.items()
                      if n == 10 and not rows[int(key)][1])
    if examples:
        key, a, b = examples[0]
        print("EXAMPLE", json.dumps(rows[int(key)][0][a:b][:240]))
    for minimum in (1, 6, 10):
        plan = {key: True for (key, a, b), n in votes.items() if n >= minimum}
        miss, extra = score(rows, plan)
        print("CONSENSUS", minimum, len(miss), len(extra))


if __name__ == "__main__":
    k = int(sys.argv[1])
    request, rows, name = dev(k, allow_empty=True)
    print("AUDIT", name, json.dumps(request[:300]))
    inspect(rows, json.loads(Path("frozen/paired.json").read_text()))
