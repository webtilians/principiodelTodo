from pathlib import Path
import collections
import hashlib
import json
import re
import xml.etree.ElementTree as ET

BASE=Path(__file__).resolve().parents[1]
DOC="BOE-A-2026-26129"
FAMILIES=((2,3,"replace",9),(5,6,"replace",10),(10,11,"renumber",5),
          (13,14,"replace",3),(16,17,"replace",6))
CAP=680

def norm(node):
    return " ".join("".join(node.itertext()).split())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load():
    raw=(BASE/"source"/f"{DOC}.xml").read_bytes()
    pin=json.loads((BASE/"pins.json").read_text())[DOC]
    assert digest(raw)==pin
    body=[x for t in ET.fromstring(raw).findall(".//texto") for x in t]
    tables={}
    for i,j,op,size in FAMILIES:
        label=norm(body[i])
        assert body[i].tag=="p" and body[j].tag=="blockquote" and j==i+1
        assert ("se sustituye la tabla" in label)==(op=="replace")
        assert ("pasa a renumerarse" in label)==(op=="renumber")
        trs=body[j].findall(".//tr")
        headers=tuple(norm(x).strip("«»") for x in trs[0])
        assert headers==("Nombre","Puesto","Municipio","Provincia")
        cells={}
        for ordinal,tr in enumerate(trs[1:],1):
            values=tuple(norm(x) for x in tr)
            m=re.search(r"\[(\d{5})\]",values[0])
            assert len(values)==4 and m is not None and m[1] not in cells
            cells[m[1]]=(ordinal,values)
        assert len(cells)==size
        tables[j]=dict(position=j,operative=i,operation=op,label=label,
                       full=norm(body[j]),headers=headers,cells=cells)
    return pin,tables

def payload(t,id,mode):
    if id is not None and id not in t["cells"]:
        return None
    if mode=="row" and id is not None:
        row=t["cells"][id]
        pack={"op":t["label"],"columns":t["headers"],"values":row[1]}
        raw=json.dumps(pack,ensure_ascii=False,separators=(",",":")).encode()
        # Verify the exact text that passed through the budget envelope.
        back=json.loads(raw)
        assert tuple(back["values"])==row[1] and tuple(back["columns"])==t["headers"]
        assert all(k not in raw.decode() for k in t["cells"] if k!=id)
        return raw,(row[0],)
    raw=(t["label"]+"\n"+t["full"]).encode()
    return raw,tuple(ordinal for ordinal,_ in t["cells"].values())

def cases(tables):
    order=list(tables)
    for n,j in enumerate(order):
        t=tables[j]
        for id in t["cells"]:
            yield ("row",j,id)
        yield ("list",j,None)
        id=next(iter(t["cells"]))
        wrong=order[(n+1)%len(order)]
        assert id not in tables[wrong]["cells"]
        yield ("negative",wrong,id)

def run(pin,tables,queries):
    results={}
    for kind,j,id in queries:
        t=tables[j]
        arms={}
        for mode in ("full","row"):
            p=payload(t,id,mode)
            if p is None or len(p[0])>CAP:
                arms[mode]=dict(sent=False,size=None if p is None else len(p[0]))
            else:
                r,ordinals=p
                assert kind!="negative"
                need={o for o,_ in t["cells"].values()} if id is None else {t["cells"][id][0]}
                assert need<=set(ordinals)
                arms[mode]=dict(sent=True,size=len(r),sha256=digest(r),document=DOC,
                    scope=j,operation=t["operation"],operative=t["operative"],physical_rows=ordinals,
                    source_sha256=pin,single=bool(id is not None and len(ordinals)==1))
        results[(kind,j,id)]=arms
    return results

if __name__=="__main__":
    pin,t=load()
    qs=list(cases(t))
    assert collections.Counter(x[0] for x in qs)=={"row":33,"list":5,"negative":5}
    out=run(pin,t,qs)
    assert out==run(pin,t,reversed(qs))
    totals={}
    for (kind,_,_),arms in out.items():
        for arm,v in arms.items():
            totals.setdefault(kind,collections.Counter())[arm]+=v["sent"]
    assert totals["list"]["full"]==totals["list"]["row"]
    print(json.dumps({"totals":totals,"trace":[[k,v] for k,v in out.items()]},sort_keys=True,separators=(",",":")))
