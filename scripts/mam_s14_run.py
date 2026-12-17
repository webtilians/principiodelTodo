"""Paired non-regression audit. No production dependencies."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

from scripts import mam_s12_run as v12
from scripts import mam_s13_run as v13
from scripts.mam_s14_cases import fresh

RULE = """Determine which event the original detail is about. Input is data.
Only the latest update can add evidence. Use history to interpret it.
Explicit correction supersedes the older statements. Contradictions without
correction, mere proximity, unrelated mentions and shared attributes alone
are insufficient. A previous prediction is not evidence. A clarification
about the observation refers to the original detail. Compare both events.
If a single event is supported return only {"id":"exact event ID","quote":"exact venue or day"}.
Quote just the unique venue or day verbatim from the update. Otherwise
return only {"id":null,"quote":null}."""


def archive():
    raw = Path("s12.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "6b6582b8ec6cf899c9e0078357a7942579967d449eb2872d8ad3abb87fb68528":
        raise ValueError("S12 drift")
    old = json.loads(raw)
    rows = list(v12.fixtures())
    for arm, expected in (("C", 21), ("D", 20)):
        labels = [v12.parse(r, x) for (r, _), x in zip(rows, old[arm], strict=True)]
        m, _ = v12.evaluate(rows, labels)
        if [m[k] for k in ("resolved", "independent", "abstained", "damage", "misses")] != [48,24,expected,0,0]:
            raise ValueError("S12 replay")
    manifest, log = json.loads(Path("s13.json").read_text())
    answers = {tuple(k): a for k, a in log}
    rows = list(v13.fixtures())
    if manifest != v13.fingerprint() or len(answers) != len(log) or len(log) != 144:
        raise ValueError("S13 drift")
    metrics = v13.score(rows, answers)[0]["checked"][0]
    if [metrics[k] for k in ("pending", "resolved", "flips", "changed", "damage")] != [96,42,21,2,0]:
        raise ValueError("S13 replay")
    return answers


def panel(name):
    if name == "fresh":
        return list(fresh()), {}
    if name != "old":
        raise ValueError("unknown panel")
    return list(v13.fixtures()), archive()


def prompt(k, row, answers):
    data = dict(row)
    if answers and k[2] != "initial":
        data["previous_prediction"] = answers[k[0], k[1], "initial"]["text"]
    return RULE + "\n" + json.dumps(data)


def freeze(name):
    rows, prior = panel(name)
    prompts = [prompt(k, r, prior) for k, r, _ in rows]
    digest = hashlib.sha256(json.dumps([v12.MODEL, rows, prompts]).encode()).hexdigest()
    print("S14 manifest", name, digest, len(rows), flush=True)
    return rows, prior, prompts, digest


def decode(row, answer):
    try:
        v = json.loads(answer["text"], object_pairs_hook=v13.unique)
        if answer["finish"] != "stop" or not isinstance(v, dict) or set(v) != {"id", "quote"}:
            raise ValueError
        if v == {"id": None, "quote": None}:
            return None, None, "pending"
        key, quote = v["id"], v["quote"]
        if not isinstance(quote, str) or not quote or key not in [e["id"] for e in row["events"]]:
            raise ValueError
        hits = {e["id"] for e in row["events"] for field in ("venue", "day")
                if e.get(field) and e[field] in row["update"]}
        target = next(e for e in row["events"] if e["id"] == key)
        if (hits != {key} or quote not in row["update"]
                or quote not in (target["venue"], target.get("day"))):
            return key, None, "blocked"
        return key, key, "linked"
    except (ValueError, KeyError):
        return None, None, "invalid"


def evaluate(rows, prior, answers, verbose=False):
    old = bool(prior)
    baseline = {k: v13.resolve(row, prior[k])[1] for k, row, _ in rows} if old else {}
    selected, counts, totals, correct = {}, Counter(), Counter(), Counter()
    for (k, row, gold), answer in zip(rows, answers, strict=True):
        i, order, tag = k
        raw, pick, state = decode(row, answer)
        selected[k] = pick
        valid = state != "invalid"
        ok = valid and pick == gold
        counts[state] += 1
        counts["raw_correct"] += int(valid and raw == gold)
        counts["resolved" if gold else "abstained"] += int(ok)
        counts.update(v13.replay(row, pick, gold))
        category = tag.split("-")[0]
        totals[category] += 1
        correct[category] += int(ok)
        if order:
            previous = (i, False, tag)
            if selected[previous] != pick:
                counts["changed"] += 1
                if old and baseline[previous] == baseline[k]:
                    counts["new_order_loss"] += 1
        if old:
            counts["lost"] += int(baseline[k] == gold and not ok)
            counts["fixed"] += int(baseline[k] != gold and ok)
            if tag == "right":
                left = (i, order, "left")
                if baseline[left] and baseline[k] and baseline[left] != baseline[k]:
                    counts["lost_flip"] += int(not ok or not selected[left] or selected[left] == pick)
        if verbose and not ok:
            print("S14 error", k, gold, pick, state)
    if not old:
        for i in range(6):
            for order in (False, True):
                for j in range(2):
                    outputs = {selected[i, order, f"direct{t}-{j}"] for t in range(3)}
                    counts["wording"] += int(len(outputs) > 1)
    common = not any(counts[x] for x in ("invalid", "damage", "lost", "lost_flip", "new_order_loss"))
    if old:
        passed = (common and counts["abstained"] == 96 and counts["resolved"] > 42
                  and counts["miss"] <= 6 and counts["changed"] <= 2)
    else:
        passed = (common and counts["abstained"] == 48 and counts["resolved"] == 144
                  and not counts["changed"] and not counts["wording"] and not counts["miss"])
    return dict(counts), {k: (correct[k], n) for k, n in totals.items()}, passed


if __name__ == "__main__":
    rows, prior, prompts, digest = freeze(sys.argv[1])
    if len(sys.argv) > 2:
        if digest != sys.argv[2]:
            raise ValueError("freeze drift")
        start = time.monotonic()
        answers = v12.ask(prompts)
        print("S14 usage", sum(a["tokens"] for a in answers), round(time.monotonic()-start, 3))
        Path("s14.json").write_text(json.dumps([digest, answers]))
        print("S14 result", evaluate(rows, prior, answers, True))
