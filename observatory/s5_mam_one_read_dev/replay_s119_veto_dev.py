"""Replay only dual/contrast from #392; no model client is invoked.

In the frozen workflow's checkout layout, run with three paths:
trial19-dual.zip trial19-contrast.zip s113-verified-inputs.zip.
Requires frozen workflow checkouts e2e4b4b (base), 22c23f9 (S1.17),
5ae3479 (S1.18), bf5993b (S1.19), and the previous two DEV tests.
Artifacts: 17285522424 (dual), 17285592463 (contrast), 17171220268 (inputs).
Original runs must reproduce exactly before any candidate is scored.
The candidate may reuse an answer only for the same full prompt, response
budget and occurrence within the shared-baseline prompt cache. Unknown
requests stop that round; no answer is borrowed from a similar prompt.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

from scripts import mam_s119 as frozen, modality
from s119_evidence_intent_dev import distinguish
from s119_same_claim_gate_dev import scoped

original = modality.classify


class VetoOnly(modality.Modal):
    def plan(self, state):
        masked = modality.guard.without_names(state, state["history"][-1])
        wanted = modality.guard.topics(state["detail"])

        def veto(text):
            original_label = original(text)
            if text != masked or original_label == "?" or len(wanted) != 1:
                return original_label
            subject = modality.guard.PATTERNS[next(iter(wanted))]
            # Use the same topic vocabulary as the frozen policy, not bank labels.
            target_clauses = [c.strip() for c in split_clauses(text)
                              if subject.search(c)]
            # Keep original shortcut eligibility; never expand it.
            if len(target_clauses) != 1:
                return original_label
            clause = target_clauses[0]
            match = subject.search(clause)
            if scoped(lambda p: distinguish(original, p), text,
                      match.group()) != original_label:
                self.routes["dev_veto"] += 1
                return "?"
            return original_label

        with patch.object(modality, "classify", veto):
            return super().plan(state)


def split_clauses(text):
    from s119_same_claim_gate_dev import SENTENCES
    return SENTENCES.split(text)


class CacheMiss(RuntimeError):
    pass


def capture(panel, log, archived):
    answers = iter(log)
    seen, lookup = Counter(), {}

    def model(prompts, cap):
        expected, outputs = next(answers)
        assert expected == frozen.s.old.ref.digest([prompts, cap])
        for prompt, answer in zip(prompts, outputs, strict=True):
            seen[prompt, cap] += 1
            lookup[prompt, cap, seen[prompt, cap]] = answer
        return outputs

    assert frozen.evaluate(panel, model) == archived
    assert next(answers, None) is None
    return lookup


def candidate(panel, lookup):
    seen = Counter()

    def model(prompts, cap):
        out = []
        for prompt in prompts:
            seen[prompt, cap] += 1
            key = (prompt, cap, seen[prompt, cap])
            if key not in lookup:
                raise CacheMiss((cap, key[-1], frozen.s.old.ref.digest([prompt, cap])))
            out.append(lookup[key])
        return out

    with patch.object(frozen, "Modal", VetoOnly):
        return frozen.evaluate(panel, model)


def compare(original_run, altered_run):
    def checks(run, arm):
        return {tuple(row[:-1]): row[-1] for row in run[arm]["data"]["checks"]}

    for control in ("D", "C"):
        assert original_run[control] == altered_run[control]
    old = checks(original_run, "M")
    new = checks(altered_run, "M")
    assert old.keys() == new.keys()
    return dict(checks=len(old), old=sum(old.values()), new=sum(new.values()),
                gained=[k for k in old if not old[k] and new[k]],
                lost=[k for k in old if old[k] and not new[k]],
                loss_vs_C=sum(checks(altered_run, "C")[k] and not new[k] for k in old),
                loss_vs_D=sum(checks(altered_run, "D")[k] and not new[k] for k in old),
                vetoes=altered_run["M"]["routes"].get("dev_veto", 0))


def main():
    dual, contrast, verified = map(Path, sys.argv[1:])
    fixture = Path("s112-contrast/s112.json")
    with ZipFile(verified) as z:
        data = z.read(str(fixture))
    fixture.parent.mkdir(exist_ok=True)
    if fixture.exists():
        assert fixture.read_bytes() == data
    else:
        fixture.write_bytes(data)
    for panel, p in (("dual", dual), ("contrast", contrast)):
        with ZipFile(p) as z:
            rounds = json.loads(z.read("s119.json"))
        assert len(rounds) == 3
        for i, (log, archived) in enumerate(rounds):
            lookup = capture(panel, log, archived)
            try:
                result = compare(archived, candidate(panel, lookup))
            except CacheMiss as exc:
                result = dict(blocked="no archived response for exact request",
                              request=exc.args[0])
            print(panel, i, "baseline reproduced", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
