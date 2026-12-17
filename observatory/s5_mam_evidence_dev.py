"""Isolated S5-style ranker and MAM citation boundary; synthetic DEV only."""
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from infinito3.persistent_memory import HashEmbeddingProvider

BANK = Path(__file__).with_name("s5_mam_evidence_bank_dev.json")
ARMS = ("project_rrf", "linked", "linked_checked")
FIELDS = {
    "deadline": r"\b(?:plazo|fecha limite)\b",
    "venue": r"\bubicacion\b",
    "channel": r"\bcanal\b",
}


def field_for(query):
    norm = "".join(c for c in unicodedata.normalize("NFD", query.casefold()) if not unicodedata.combining(c))
    norm = re.sub(r"\bno me refiero a\s+[^.!?;]+", "", norm)
    found = [field for field, regex in FIELDS.items() if re.search(regex, norm)]
    return found[0] if len(found) == 1 else None


def order(rows, query, encoder):
    q = encoder.embed(query)
    semantic = sorted(rows, key=lambda x: (-sum(a*b for a,b in zip(q,encoder.embed(x[6]),strict=True)),x[0]))
    newest = sorted(rows, key=lambda x:(-x[2],x[0]))
    a,b = ({row[0]:i for i,row in enumerate(x,1)} for x in (semantic,newest))
    return sorted(rows,key=lambda x:(-(1/(60+a[x[0]])+1/(60+b[x[0]])),x[0]))


def select(rows, project, day, query, checkpoint, arm, encoder):
    if project is None:
        return "clarify", []
    visible = {r[0]:r for r in rows if r[1] == project and r[2] <= day}
    ranked = order(list(visible.values()), query, encoder)
    if arm != "project_rrf":
        linked = dict.fromkeys(i for i in checkpoint.get(project, ()) if i in visible)
        ranked = [visible[i] for i in linked] + [r for r in ranked if r[0] not in linked]
    if arm == "linked_checked":
        field = field_for(query)
        if field is None:
            return "clarify", []
        eligible = {r[0]:r for r in ranked if r[3] == field}
        retired = {r[5] for r in eligible.values()
                   if r[5] in eligible and eligible[r[5]][2] < r[2]}
        ranked = [r for r in ranked if r[0] in eligible and r[0] not in retired]

    if not ranked:
        return "missing", []
    by_value = {}
    for r in ranked:
        by_value.setdefault(r[4], r)
    if arm == "linked_checked" and len(by_value) > 1:
        picked = list(by_value.values())
        kind = "conflict"
    else:
        picked, kind = ranked[:1], "answer"
    if len(picked)>2 or len("\n".join(f"{r[0]} {r[6]}" for r in picked).encode())>320:
        return "clarify", []
    return kind, sorted(r[0] for r in picked)


def evaluate():
    b = json.loads(BANK.read_text())
    rows, cards = b["rows"], b["checkpoints"]
    keys = {r[0]:r for r in rows}
    emb = HashEmbeddingProvider(128)
    scores = {a: Counter() for a in ARMS}
    strata, trace = {}, []
    for project,day,q,field,kind,ids,case in b["cases"]:
        for label,seq in (("normal",rows),("reverse",list(reversed(rows)))):
            group = strata.setdefault(case,{a:Counter() for a in ARMS})
            outcomes = {a:select(seq,project,day,q,cards,a,emb) for a in ARMS}
            for a,r in outcomes.items():
                act, cited = r
                wrong_scope = any(keys[i][1]!=project or keys[i][2]>day or
                                  (field is not None and keys[i][3]!=field) for i in cited)
                lost = (outcomes["linked"]==(kind,ids) and r!=(kind,ids))
                m = dict(n=1,exact=r==(kind,ids),wrong_scope=wrong_scope,
                         lost_linked=lost, lost_project_rrf=outcomes["project_rrf"]==(kind,ids) and r!=(kind,ids))
                scores[a].update(m)
                group[a].update(m)
            trace.append({"query":q,"day":day,"order":label,"expected":[kind,ids],"arms":outcomes})
    g = scores["linked_checked"]
    return {"scores":scores,"strata":strata,"pass":g["exact"]*100>=g["n"]*80 and not g["wrong_scope"]
            and not g["lost_linked"] and not g["lost_project_rrf"],"trace":trace}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
