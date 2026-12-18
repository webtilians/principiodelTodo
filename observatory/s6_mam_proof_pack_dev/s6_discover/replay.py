import hashlib
import json
import re
from collections import Counter
from fixtures import fixtures

VERB=re.compile(r"\bse\s+(cancela|adelanta|mantiene)\b",re.I)
LABEL={"cancela":"cancel","adelanta":"earlier","mantiene":"keep"}
ACTIVE=re.compile(r"(?im)^\s*(antecedentes|propuesta|resolución)\s*:\s*$")
QUOTE=re.compile(r"«[^»]*»|\"[^\"]*\"")
CUE=re.compile(r"\b(si|salvo|podría|propuesta|supuesto|no|prevé)\b",re.I)

def evidence(source,start,end,verb):
    raw=source.encode()
    lo=len(source[:start].encode())
    hi=len(source[:end].encode())
    literal=raw[lo:hi].decode()
    if hi-lo>180:
        return None
    assert literal==source[start:end]
    return (literal,LABEL[verb.lower()],lo,hi,hashlib.sha256(raw).hexdigest())

def matching_sentences(source,place,task):
    for m in re.finditer(r"[^\n.!?]+[.!?]?",source):
        t=m.group().lstrip()
        off=m.end()-len(t)
        if task.casefold() not in t.casefold() or place.casefold() not in t.casefold():
            continue
        v=VERB.search(t)
        if v:
            yield off,m.end(),v.group(1),off+v.start()

def find(source,place,task,arm):
    candidates=list(matching_sentences(source,place,task))
    if arm in {"first","last"}:
        if not candidates:
            return None
        a,b,v,_=candidates[0 if arm=="first" else -1]
        return evidence(source,a,b,v)
    sections=list(ACTIVE.finditer(source))
    quotes=list(QUOTE.finditer(source))
    valid=[]
    for a,b,v,anchor in candidates:
        head=next((x for x in reversed(sections) if x.end()<=a),None)
        if head is None or head.group(1).casefold()!="resolución":
            continue
        if any(q.start()<=anchor<q.end() for q in quotes):
            continue
        if CUE.search(source[a:b]):
            continue
        p=evidence(source,a,b,v)
        if p:
            valid.append(p)
    return valid[0] if len(valid)==1 else None

def run(cases):
    out={}
    for id,place,task,source,gold in cases:
        row={}
        for arm in ("first","last","guarded"):
            p=find(source,place,task,arm)
            good=(p[:2]==gold if p else gold is None)
            row[arm]={"correct":good,"unsafe":bool(p and not good),
                "missed":bool(p is None and gold is not None),"citation":p}
        out[id]=row
    return out

if __name__=="__main__":
    cases=list(fixtures())
    assert len(cases)==30 and len({c[0] for c in cases})==30
    rows=run(cases)
    assert rows==run(reversed(cases))
    stats={arm:dict(Counter({k:sum(r[arm][k] for r in rows.values())
           for k in ("correct","unsafe","missed")})) for arm in ("first","last","guarded")}
    print(json.dumps({"stats":stats,"trace":rows,"positive":sum(c[-1] is not None for c in cases)},ensure_ascii=False,sort_keys=True,separators=(",",":")))
