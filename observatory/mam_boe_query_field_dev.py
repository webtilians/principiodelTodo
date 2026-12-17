"""DEV2 query-side guarded lexical selectors, no memory writes."""
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from observatory.mam_boe_siblings_dev import BANK as DOCS, roots

BANK = Path(__file__).with_name("mam_boe_query_field_bank_dev.json")
PATTERNS = {
    "application": r"\b(?:solicitud(?:es)?|inscripcion(?:es)?)\b",
    "cure": r"\bsubsan\w+\b",
    "syllabus": r"\btemario\b",
    "destinations": r"\bdestinos?\b",
}
NEG = re.compile(r"\bno (?:me refiero a|pregunto por)\s+[^.!?;]+")


def select(q, guarded):
    q = "".join(c for c in unicodedata.normalize("NFD", q.casefold()) if not unicodedata.combining(c))
    if guarded:
        q = NEG.sub("", q)
    fields = sorted((m.start(), k) for k, p in PATTERNS.items() if (m := re.search(p, q)))
    if not fields or (guarded and len(fields) != 1):
        return None
    field = fields[0][1]
    scope = "all"
    if field == "destinations":
        scopes = [k for k, p in (("A1", r"\b(?:a1|humanidades)\b"), ("S1", r"\bs1\b")) if re.search(p,q)]
        if len(scopes) != 1:
            return None
        scope = scopes[0]
    return field, scope


def evaluate():
    b = json.loads(DOCS.read_text())
    m, rows = b["metadata"], b["rows"]
    lookup = roots(m)
    old = [(d,day,q,gold,"regression") for d,_,_,day,q,gold in b["cases"]]
    new = json.loads(BANK.read_text())
    out, trace = {}, []
    for dossier, day, q, gold, label in old+new:
        sample = {"label":label,"question":q,"expected":gold,"actual":{}}
        for a in ("first", "guarded"):
            typed = select(q,a=="guarded")
            for seq in (rows, list(reversed(rows))):
                if typed is None:
                    selected = "clarify"
                else:
                    good = [r for r in seq if lookup[r[0]] == dossier and tuple(r[1:3]) == typed
                            and m[r[0]]["published"] <= day]
                    hit = max(good, default=None, key=lambda x:(m[x[0]]["published"],x[0]))
                    selected = hit[0] if hit else None
                out.setdefault(label, {}).setdefault(a, Counter()).update(
                    n=1, correct=selected==gold, wrong_citation=selected not in {None,"clarify",gold},
                    clarified=selected=="clarify", false_missing=selected is None and gold is not None)
                sample["actual"][a] = selected
        trace.append(sample)
    return {"stats":out,"trace":trace}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
