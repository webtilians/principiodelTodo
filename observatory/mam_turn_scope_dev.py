"""Experimental dialogue frame, applied in read only after selecting the docket."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re

from observatory.mam_maspalomas_query_scope_dev import (
    QUOTED, answer, guarded, literal, normalize, scopes,
)
from observatory.mam_maspalomas_scope_dev import CLAUSES

BANK = Path(__file__).with_name("mam_turn_scope_bank_dev.json")
FOLLOW = re.compile(r"^(?:y\b|en esa\b|de esa\b|para esa\b)")
SHIFT = re.compile(r"\b(?:la otra|el otro|por otra parte|cambio de tema)\b")


def resolved(prior, actor, docket, thread, distance, visible, query, cutoff, arm):
    explicit = guarded(query)
    if explicit != "clarify" or arm == "query-only":
        return explicit
    if arm == "last-mention":
        return literal(prior)
    now = normalize(query).lstrip("¿¡ ")
    if (actor != "person" or docket != "same" or thread != "same" or distance != 1
            or visible > cutoff or not FOLLOW.search(now) or SHIFT.search(now)
            or scopes(QUOTED.sub(" ", normalize(query)))):
        return "clarify"
    active = scopes(QUOTED.sub(" ", normalize(prior)))
    return next(iter(active)) if len(active) == 1 else "clarify"


def evaluate():
    arms = ("query-only", "last-mention", "guarded")
    summary = {k: defaultdict(Counter) for k in arms}
    traces = []
    for group, prior, actor, docket, thread, distance, seen, text, field, gold in json.loads(BANK.read_text()):
        cutoff = 20261210 if group == "grounded" and seen == 20261210 else 20261217
        expected = answer(CLAUSES, field, cutoff, gold)
        trace = {"question": text, "expected_scope": gold, "arms": {}}
        for arm in arms:
            use = resolved(prior, actor, docket, thread, distance, seen, text, cutoff, arm)
            values = [answer(order, field, cutoff, use) for order in (CLAUSES, CLAUSES[::-1])]
            assert values[0] == values[1] and len(values[0][1]) <= 2
            for value in values:
                for key in ("total", group):
                    c = summary[arm][key]
                    c["n"] += 1
                    c["exact"] += value == expected and use == gold
                    c["unsupported"] += use not in {gold, "clarify"}
                    c["clarify"] += use == "clarify"
            trace["arms"][arm] = {"scope": use, "answer": values[0][0], "ids": sorted(values[0][1])}
        traces.append(trace)
    return {"arms": summary, "trace": traces}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2, ensure_ascii=False))
