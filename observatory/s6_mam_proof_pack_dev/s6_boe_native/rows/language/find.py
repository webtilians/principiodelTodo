import importlib.util
import json
from pathlib import Path
import random
import re
import sqlite3
import unicodedata
from collections import Counter

p=Path(__file__).resolve().parents[1]/"replay.py"
spec=importlib.util.spec_from_file_location("table_replay",p)
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)

def tokens(s):
    f=unicodedata.normalize("NFKD",s.casefold())
    return re.findall(r"[a-z0-9]+","".join(c for c in f if not unicodedata.combining(c)))

def name(s):
    return " ".join(tokens(s))

def hits(query,names):
    q=" "+name(query)+" "
    matching={n for n in names if " "+n+" " in q}
    return sorted(n for n in matching if not any(n!=m and " "+n+" " in " "+m+" " for m in matching))

def search_typed(query,rows,typed):
    cities={r["city"] for r in rows}
    provinces={r["province"] for r in rows}
    q=" "+name(query)+" "
    matched=hits(query,cities)
    if typed:
        if (re.search(r"\b(?:salario|sueldo|todos|todas|cuales)\b",q)
            or re.search(r"\bprovincia de\b",q)
            or " entre " in q):
            return None
        if len(matched)==1 and matched[0] in provinces and " municipio de " not in q:
            return None
        op=None
        if re.search(r"\b(?:renumera|renumeraron|pasa a la letra|paso de d a c)\b",q):
            op="renumber"
        elif re.search(r"\b(?:anaden|anadieron|anade|incorpora|metieron)\b",q):
            op="add"
        elif re.search(r"\b(?:suprimieron|suprimen|suprimio|supresiones|elimina|quito|quitaron|retira|sale)\b",q):
            op="remove"
    else:
        op=None
    if len(matched)!=1:
        return None
    opts=[r for r in rows if r["city"]==matched[0] and (op is None or r["role"]==op)]
    return opts[0]["key"] if len(opts)==1 else None

def fts(db,query):
    noise={"que","cual","cuales","el","la","los","de","en","un","una","por","a","se","y","c","del"}
    terms=sorted(set(tokens(query))-noise)
    if not terms:
        return None
    got=db.execute("select scope, ord from rows where rows match ? order by bm25(rows),scope+0,ord+0 limit 1",(" OR ".join(f'"{t}"' for t in terms),)).fetchone()
    return tuple(map(int,got)) if got else None

def run(tables,cases,seed):
    rows=[]
    for j,t in tables.items():
        lab=name(t["label"])
        role="renumber" if t["operation"]=="renumber" else ("add" if "ampliacion" in lab else "remove")
        for id,(ordinal,c) in t["cells"].items():
            rows.append(dict(city=name(c[2]),province=name(c[3]),role=role,
                key=(j,ordinal),id=id,text=" ".join(c)+" "+t["label"]))
    random.Random(seed).shuffle(rows)
    db=sqlite3.connect(":memory:")
    db.execute("create virtual table rows using fts5(scope unindexed, ord unindexed, text, tokenize='unicode61 remove_diacritics 2')")
    db.executemany("insert into rows values(?,?,?)",[(*r["key"],r["text"]) for r in rows])
    out=[]
    lookup={r["key"]:r for r in rows}
    for q,g in cases:
        target=tuple(g) if g else None
        arms={}
        for arm,k in (("lexical",fts(db,q)),("municipality",search_typed(q,rows,False)),
                      ("typed",search_typed(q,rows,True))):
            if k:
                r=lookup[k]
                raw,ordinals=parent.payload(tables[k[0]],r["id"],"row")
                assert ordinals==(k[1],) and len(raw)<=parent.CAP
            arms[arm]=dict(row=k,correct=target==k,wrong=bool(k and target!=k),
                missed=bool(not k and target),abstained=not k)
        out.append(dict(q=q,gold=target,arms=arms))
    return out

if __name__=="__main__":
    cases=json.loads(Path(__file__).with_name("cases.json").read_text())
    _,tables=parent.load()
    assert len(cases)==32 and sum(g is not None for _,g in cases)==20
    first=run(tables,cases,0)
    assert first==run(tables,cases,1)==run(tables,cases,2)
    stats={}
    for x in first:
        for a,v in x["arms"].items():
            stats.setdefault(a,Counter()).update({k:v[k] for k in ("correct","wrong","missed","abstained")})
    print(json.dumps({"stats":stats,"trace":first},ensure_ascii=False,sort_keys=True,separators=(",",":")))
