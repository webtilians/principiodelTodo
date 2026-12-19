from pathlib import Path
import importlib.util
import json,re
from collections import Counter
BASE=Path(__file__).resolve().parent
def get(path,n):
    s=importlib.util.spec_from_file_location(n,path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m
prev=get(BASE.parent/"audit.py","phrasing")
old=prev.old
def proposed(q,rows):
    # Recognize a single terminal phrase. Unknown scope isn't silently removed.
    m=re.search(r"[,?.]\s*(?:no|excepto)\s+(?:la\s+|en\s+)?([\w ]+)[.?]*$",q,re.I)
    if not m or re.search(r"[«»;]|\b(?:antes|ahora)\b",q,re.I):
        return prev.candidate(q,rows)
    exc=old.exact.name(m[1])
    head=q[:m.start()]
    if exc in ("tesoreria","secretaria","intervencion"):
        keep=[x for x in rows if not re.search(r"\b"+exc+r"\b",x["office"])]
    elif re.fullmatch(r"edicion 20\d\d",exc):
        y=int(exc.split()[-1])
        keep=[x for x in rows if y not in x["edition"]]
    elif exc in {x["province"] for x in rows}|{"rioja"}:
        keep=[x for x in rows if x["province"]!=exc]
    else:
        return prev.candidate(q,rows)
    # Negative filtering must not remove the positive query's city from the
    # gazetteer and permit a different one to be identified.
    if old.exact.hits(head,{x["city"] for x in rows})!=old.exact.hits(head,{x["city"] for x in keep}):
        return None
    return prev.candidate(head,keep)

def evaluate(cs,rs):
    out=[]
    lookup={r["key"]:r for r in rs}
    for q,g in cs:
        a={}
        for arm,key in (("current",prev.candidate(q,rs)),("local",proposed(q,rs))):
            if key:
                r=lookup[key]
                b=json.dumps([r["label"],r["headers"],r["cells"]],ensure_ascii=False,separators=(",",":")).encode()
                assert len(b)<=680
            a[arm]={"key":key,"correct":key==g,"wrong":bool(key and key!=g),"missed":bool(not key and g)}
        out.append(dict(q=q,gold=g,arms=a))
    return out

if __name__=="__main__":
    new,older=old.load()
    hand=json.loads((BASE/"cases.json").read_text())
    phrase=[(q,g) for _,q,g in json.loads((BASE.parent/"cases.json").read_text())]
    original=[(q,None if not loc else next(r["key"] for r in new if r["scope"]==loc))
              for q,loc in json.loads((BASE.parents[2]/"cases.json").read_text())]
    pairs=[]
    for op,city,yes,no,id in old.decode("pairs.json"):
        pairs += [(f"¿Qué puesto {op} en {city} ({province})?",target)
                  for province,target in ((yes,"2026:"+id),(no,None))]
    ds={"new":(hand,new+older),"phrasing":(phrase,new+older),
        "original":(original,new),"paired":(pairs,new),"transfer":(old.decode("transfer.json"),new+older)}
    stats={}
    for name,(cs,rs) in ds.items():
        out=evaluate(cs,rs)
        assert out==evaluate(cs,list(reversed(rs)))
        s={}
        for x in out:
            for a,r in x["arms"].items():
                s.setdefault(a,Counter()).update({k:r[k] for k in ("correct","wrong","missed")})
        stats[name]=dict(stats=s,positives=sum(bool(g) for _,g in cs),trace=out)
    print(json.dumps(stats,ensure_ascii=False,sort_keys=True,separators=(",",":")))
