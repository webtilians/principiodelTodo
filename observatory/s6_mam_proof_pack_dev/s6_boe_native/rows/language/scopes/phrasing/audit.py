import importlib.util
from pathlib import Path
import json,re
from collections import Counter

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("scopes",BASE.parent/"replay.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
def candidate(q,rows):
    norm=old.exact.name(q)
    if re.search(r"\bno (?:la|el|en|busco|quiero)\b",norm):
        return None
    provs={r["province"] for r in rows}
    parts=q.split(",")
    if len(parts)==2 and old.exact.name(parts[1]) in provs:
        q=parts[0]+" ("+parts[1].strip().rstrip("?")+")"
    q=re.sub(r"\b(?:convocatoria|concurso) de (20\d\d)\b",r"edición \1",q,flags=re.I)
    pub=re.search(r"\baviso publicado en (20\d\d)\b",q,re.I)
    if pub:
        rows=[r for r in rows if r["key"].startswith(pub[1]+":")]
    return old.guarded(q,rows)[0]

def check(cases,rows):
    result=[]
    for group,q,gold in cases:
        row={}
        for arm,key in (("current",old.guarded(q,rows)[0]),("candidate",candidate(q,rows))):
            if key:
                r=next(r for r in rows if r["key"]==key)
                envelope=json.dumps({"operation":r["label"],"columns":r["headers"],"values":r["cells"]},ensure_ascii=False,separators=(",",":")).encode()
                assert len(envelope)<=680
            row[arm]=dict(key=key,correct=key==gold,wrong=bool(key and key!=gold),missed=bool(not key and gold))
        result.append(dict(group=group,q=q,gold=gold,arms=row))
    return result

def inherited(new,older):
    pairs=[]
    for op,city,yes,no,id in old.decode("pairs.json"):
        pairs+=[("previous_pairs",f"¿Qué puesto {op} en {city} ({province})?",target)
                for province,target in ((yes,"2026:"+id),(no,None))]
    transfer=[("previous_transfer",q,g) for q,g in old.decode("transfer.json")]
    original=[("previous_original",q,None if not loc else next(r["key"] for r in new if r["scope"]==loc))
              for q,loc in json.loads((BASE.parents[1]/"cases.json").read_text())]
    return check(pairs+original,new)+check(transfer,new+older)

if __name__=="__main__":
    new,older=old.load()
    cases=json.loads((BASE/"cases.json").read_text())
    assert len(cases)==24
    rows=check(cases,new+older)
    assert rows==check(cases,list(reversed(new+older)))
    rows+=inherited(new,older)
    totals={}
    for x in rows:
        t=totals.setdefault(x["group"],{})
        for a,v in x["arms"].items():
            t.setdefault(a,Counter()).update({k:v[k] for k in ("correct","wrong","missed")})
    print(json.dumps({"stats":totals,"trace":rows},ensure_ascii=False,sort_keys=True,separators=(",",":")))
