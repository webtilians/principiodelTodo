"""R2-C.2: frozen scope x context diagnostic. No write path to memory."""
import json
from pathlib import Path
import sys

from scripts.bemula100_r2c_indexed import POLICY, build, draw, edit
from scripts.bemula100_r2c_run import Calls, MODEL, dev

SCOPE = POLICY + """
First identify the exact proposition or class of propositions the user
wants removed, including subject, time, and qualifiers. For each candidate
ask whether its assertion, read in its source, entails such a proposition.
Mere compatibility, background context or an activity associated with the
class is insufficient. Include equivalent wording even without shared words.
If removing a qualifier would broaden the request, retain that qualifier."""


def score(rows, edits):
    expected = {str(i) for i, row in enumerate(rows) if row[1]}
    return sorted(expected - edits.keys()), sorted(edits.keys() - expected)


def run(api, k):
    query, rows, name = dev(k, allow_empty=True)
    data = build([t for t, _, _ in rows])
    print("PROFILE", name, len(rows), sum(bool(r[1]) for r in rows), flush=True)
    arms = [(label, size, policy) for size in ([40, 20] if k == 0 else [40])
            for label, policy in [("base", POLICY), ("scope", SCOPE)]]
    history = {label+str(size): [] for label, size, _ in arms}
    failed = False
    for trial in range(5):
        for label, size, policy in arms[::1 if trial % 2 == 0 else -1]:
            key = label+str(size)
            try:
                selected = draw(api, (query, data[2]), size=size, policy=policy)
                plan = edit(data, selected)
                miss, extra = score(rows, plan)
                result = dict(plan=plan, miss=miss, extra=extra)
            except ValueError as exc:
                result = dict(invalid=type(exc).__name__)
                failed = True
            history[key].append(result)
            Path("out/scope.json").write_text(json.dumps(history, sort_keys=True))
    for key, trials in history.items():
        valid = [r for r in trials if "plan" in r]
        print("SUMMARY", name, key, len(valid),
              len({json.dumps(r["plan"], sort_keys=True) for r in valid}),
              sum(len(r["miss"]) for r in valid), sum(len(r["extra"]) for r in valid))
    if failed:
        raise RuntimeError("invalid plan")


if __name__ == "__main__":
    api = Calls()
    try:
        run(api, int(sys.argv[1]))
    finally:
        print("USAGE", MODEL, api.count, api.inputs, api.outputs)
