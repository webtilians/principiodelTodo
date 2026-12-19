from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

BASE=Path(__file__).resolve().parent
SOURCES=BASE.parents[2]/"source"
PIN="0f657b929a4811e9d9e2dd50eecd24073814154e9d68b92b56fa4b0e0c9a3863"
spec=importlib.util.spec_from_file_location("exact",BASE.parent/"find.py")
exact=importlib.util.module_from_spec(spec)
spec.loader.exec_module(exact)
def decode(n):
    return json.loads((BASE/n).read_text())
def norm(n):
    return " ".join("".join(n.itertext()).split())
def row(c,id,scope,year,editions,role,headers,label,source):
    position={exact.name(k):i for i,k in enumerate(headers)}
    return dict(city=exact.name(c[position["municipio"]]),province=exact.name(c[position["provincia"]]),
        office=exact.name(c[position["nombre"]]),key=f"{year}:{id}",edition=set(editions),
        role=role,headers=headers,cells=c,label=label,scope=scope,source=source)
def load():
    pin,t=exact.parent.load()
    modern=[]
    for j,item in t.items():
        lab=exact.name(item["label"])
        role="renumber" if item["operation"]=="renumber" else ("add" if "ampliacion" in lab else "remove")
        modern.extend(row(c,id,[j,n],2026,(2026,),role,item["headers"],item["label"],pin)
                      for id,(n,c) in item["cells"].items())
    raw=(SOURCES/"BOE-A-2025-22466.xml").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    body=[x for t in ET.fromstring(raw).findall(".//texto") for x in t]
    assert "Ampliación de la convocatoria" in norm(body[21])
    old=[]
    for i in (24,26):
        tr=body[i].findall(".//tr")
        cols=tuple(norm(x) for x in tr[0])
        assert set(map(exact.name,cols))=={"nombre","puesto","requisito de idioma","municipio","provincia"}
        for n,r in enumerate(tr[1:],1):
            c=tuple(norm(x) for x in r)
            sid=re.search(r"\[(\d{5})\]",c[cols.index("Nombre")])[1]
            old.append(row(c,sid,[i,n],2025,(2024,2025),"add",cols,
                           norm(body[21])+" "+norm(body[i-1]),PIN))
    assert len(modern)==33 and len(old)==35
    return modern,old
def guarded(q,rows):
    raw=exact.name(q)
    parens=re.findall(r"\(([^()]*)\)",q)
    bare=re.sub(r"\([^()]*\)","",q)
    # First retain baseline's bans and use the exact legacy predicate to discover
    # syntactically admissible individual candidates, not to pick a tie winner.
    admissible=[r for r in rows if exact.search_typed(bare,[r],True)==r["key"]]
    if not admissible:
        return None,"absent"
    cities=exact.hits(bare,{r["city"] for r in rows})
    if len(cities)!=1:
        return None,"insufficient"
    if cities[0] in {r["province"] for r in rows} and "municipio de " not in raw:
        return None,"insufficient"
    if parens:
        if len(parens)!=1:
            return None,"insufficient"
        province=exact.name(parens[0])
        admissible=[r for r in admissible if r["province"]==province]
    edition=set(map(int,re.findall(r"\b(?:2024|2025|2026)\b",raw))) if "edicion " in raw else set()
    if edition:
        admissible=[r for r in admissible if edition<=r["edition"]]
    offices=re.findall(r"\b(?:secretaria|tesoreria|intervencion)\b",raw)
    if len(offices)==1:
        admissible=[r for r in admissible if re.search(r"\b"+offices[0]+r"\b",r["office"])]
    elif len(offices)>1:
        return None,"insufficient"
    if len(admissible)!=1:
        return None,"insufficient" if admissible else "conflict"
    return admissible[0]["key"],"cited"
def run(cases,rows):
    out=[]
    lookup={r["key"]:r for r in rows}
    for q,g in cases:
        supported,status=guarded(q,rows)
        a={}
        for arm,k in (("legacy",exact.search_typed(q,rows,True)),("guarded",supported)):
            packet=None
            if k:
                r=lookup[k]
                encoded=json.dumps({"operation":r["label"],"columns":r["headers"],"values":r["cells"]},
                    ensure_ascii=False,separators=(",",":")).encode()
                assert len(encoded)<=680
                packet={"hash":hashlib.sha256(encoded).hexdigest(),"size":len(encoded),
                        "source":r["source"],"loc":r["scope"]}
            a[arm]={"key":k,"correct":k==g,"wrong":k is not None and k!=g,
                    "missed":k is None and g is not None,"packet":packet}
        out.append({"q":q,"expected":g,"status":status,"arms":a})
    return out
if __name__=="__main__":
    modern,old=load()
    pairs=[]
    for op,city,yes,no,id in decode("pairs.json"):
        pairs.append((f"¿Qué puesto {op} en {city} ({yes})?","2026:"+id))
        pairs.append((f"¿Qué puesto {op} en {city} ({no})?",None))
    cases=decode("transfer.json")
    original=[(q,None if not expected else next(r["key"] for r in modern if r["scope"]==expected))
              for q,expected in json.loads((BASE.parent/"cases.json").read_text())]
    by={}
    for key,qs,rs in (("pairs",pairs,modern),("transfer",cases,modern+old),("original",original,modern)):
        rows=run(qs,rs)
        assert rows==run(qs,list(reversed(rs)))
        stats={}
        for entry in rows:
            for a,v in entry["arms"].items():
                stats.setdefault(a,Counter()).update({k:v[k] for k in ("correct","wrong","missed")})
        by[key]=dict(stats=stats,trace=rows)
    print(json.dumps(by,sort_keys=True,ensure_ascii=False,separators=(",",":")))
