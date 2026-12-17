"""Conservative query-side scope in a known docket, not open language inference."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import unicodedata

from observatory.mam_maspalomas_scope_dev import CLAUSES, choose

BANK = Path(__file__).with_name("mam_maspalomas_query_scope_bank_dev.json")
ORIGINAL = re.compile(r"\b(?:primera convocatoria|convocatoria original|lista provisional)\b")
VACANT = re.compile(r"\b(?:nueva convocatoria|vacantes)\b")
QUOTED = re.compile(r'«[^»]*»|"[^"]*"|“[^”]*”')
COMPARISON = re.compile(r"\b(?:compar\w*|diferencia\w*|que cambio|se mantiene)\b")
DISCARDED = re.compile(r"\b(?:no me refiero a|no la|no las|antes de)\b[^;:,.?¿]*")
CLAUSE_BY_ID = {clause.rid: clause for clause in CLAUSES}
ARMS = ("newest", "literal", "guarded", "oracle")


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if unicodedata.category(c) != "Mn")


def scopes(text):
    return {key for key, pattern in (("original", ORIGINAL), ("vacantes", VACANT))
            if pattern.search(text)}


def literal(text):
    hits = scopes(normalize(text))
    return next(iter(hits)) if len(hits) == 1 else "compare" if hits else "clarify"


def guarded(text):
    clean = DISCARDED.sub(" ", QUOTED.sub(" ", normalize(text))).strip()
    hits = scopes(clean)
    if len(hits) == 1:
        return next(iter(hits))
    if len(hits) == 2 and COMPARISON.search(clean):
        return "compare"
    # Ignore background prose only if the final question cites one scope itself.
    parts = re.split(r"[.;]", clean)
    if len(parts) > 1:
        active = parts[-1]
        hits = scopes(active)
        if "¿" in active and len(hits) == 1:
            return next(iter(hits))
    return "clarify"


def answer(order, field, cutoff, outcome):
    if outcome == "clarify":
        return ("aclarar",), set()
    if outcome == "newest":
        value, ids = choose(order, "", cutoff, field, "field-only")
        return (value,), ids
    if outcome == "compare":
        left, ls = choose(order, "original", cutoff, field, "scoped")
        right, rs = choose(order, "vacantes", cutoff, field, "scoped")
        return (left, right), ls | rs
    value, ids = choose(order, outcome, cutoff, field, "scoped")
    return (value,), ids


def evaluate():
    details = []
    summary = {arm: defaultdict(Counter) for arm in ARMS}
    for group, text, field, cutoff, gold in json.loads(BANK.read_text()):
        expected = answer(CLAUSES, field, cutoff, gold)
        used = ("original", "vacantes") if gold == "compare" else (gold,)
        trace = {"group": group, "query": text, "expected_scope": gold, "arms": {}}
        for arm, outcome in zip(ARMS, ("newest", literal(text), guarded(text), gold)):
            results = [answer(order, field, cutoff, outcome)
                       for order in (CLAUSES, CLAUSES[::-1])]
            assert results[0] == results[1]
            for result, ids in results:
                assert len(ids) <= 2 and all(CLAUSE_BY_ID[r].visible <= cutoff for r in ids)
                for key in ("total", group):
                    c = summary[arm][key]
                    c["n"] += 1
                    c["exact"] += (result, ids) == expected
                    c["wrong_scope"] += any(CLAUSE_BY_ID[r].round not in used for r in ids)
                    c["clarify"] += outcome == "clarify"
                    c["missing_comparison"] += gold == "compare" and outcome != "compare"
            trace["arms"][arm] = {"scope": outcome, "answer": results[0][0],
                                   "ids": sorted(results[0][1])}
        details.append(trace)
    g, l = summary["guarded"], summary["literal"]
    accepted = bool(not g["total"]["wrong_scope"]
                    and g["explicit"]["exact"] and g["implicit"]["exact"]
                    and all(g[k]["exact"] >= l[k]["exact"] for k in g if k != "total"))
    return {"accepted": accepted, "arms": summary, "trace": details}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2, ensure_ascii=False))
