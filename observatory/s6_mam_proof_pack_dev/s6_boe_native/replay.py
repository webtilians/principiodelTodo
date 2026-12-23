"""Standard library; download pinned sources with fetch.sh before running."""
from pathlib import Path
import hashlib
import json
import re
import xml.etree.ElementTree as ET

BASE=Path(__file__).resolve().parent
LIMIT=680
PAT=re.compile(r"\bdebe decir:\s*«([^»]+)»",re.I)
NEW=re.compile(r"^debe decir\s*:\s*$",re.I)
OLD=re.compile(r"\bdonde dice\s*:\s*$",re.I)
SECTION=re.compile(r"^(?:primero|segundo|tercero|cuarto|quinto|sexto|séptimo|octavo|noveno|décimo)\b[^.]{0,2}\.$",re.I)
BULLET=re.compile(r"^(?:primero|segundo|tercero|cuarto|quinto|sexto|séptimo|octavo|noveno|décimo)\s*[-.]\s*[^.:!?]{1,65}\.?$",re.I)
BODY_OP=re.compile(r"\b(?:se sustituye la tabla|con el siguiente tenor literal)\b[^:]*:\s*$",re.I)
DROP=re.compile(r"\bqueda eliminado\b",re.I)

def source(id,pin):
    raw=(BASE/"source"/f"{id}.xml").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pin
    root=ET.fromstring(raw)
    return [(x.tag," ".join("".join(x.itertext()).split())) for t in root.findall(".//texto") for x in t]

def inline_hits(p):
    return list(PAT.finditer(p))

def control(rows,wide):
    spans=[]
    for i,(tag,p) in enumerate(rows):
        if tag!="p":
            continue
        spans.extend(("inline",i,n) for n,_ in enumerate(inline_hits(p)))
        if NEW.fullmatch(p) and i+1<len(rows):
            j=i+1
            if wide and BULLET.fullmatch(rows[j][1]) and j+1<len(rows) and rows[j+1][0]=="p":
                j+=1
            spans.append(("blocks",j))
        if wide and i and SECTION.fullmatch(rows[i-1][1]):
            if BODY_OP.search(p) and i+1<len(rows) and rows[i+1][0]=="blockquote":
                spans.append(("blocks",i,i+1))
            elif DROP.search(p):
                spans.append(("blocks",i))
    return spans

def pack(rows,span):
    kind,*loc=span
    if kind=="inline":
        i,n=loc
        match=inline_hits(rows[i][1])[n]
        excerpt=match.group(1)
        offsets=[len(rows[i][1][:match.start(1)].encode()),len(rows[i][1][:match.end(1)].encode())]
        assert rows[i][1].encode()[offsets[0]:offsets[1]].decode()==excerpt
    else:
        excerpt="\n".join(rows[i][1] for i in loc)
        offsets=None
    raw=excerpt.encode()
    return len(raw), hashlib.sha256(raw).hexdigest(), offsets

def run(ids,gold,pins):
    out={}
    for id in ids:
        rows=source(id,pins[id])
        wanted={tuple(s) for s in gold[id]}
        subsets={}
        for name,wide in (("local",False),("structured",True)):
            proposed=control(rows,wide)
            assert len(proposed)==len(set(proposed))
            offered={}
            for s in proposed:
                n,digest,offset=pack(rows,s)
                if n<=LIMIT:
                    offered[s]=dict(locator=s,size=n,sha256=digest,offsets=offset)
            got=set(offered)
            wrong=got-wanted
            out_of_cap={s for s in wanted if pack(rows,s)[0]>LIMIT}
            # Old-side units only: anything between a standalone old marker
            # and the subsequent standalone replacement marker.
            old=set()
            for i,(_,p) in enumerate(rows):
                if not OLD.search(p):
                    continue
                for j in range(i+1,len(rows)):
                    if NEW.fullmatch(rows[j][1]):
                        break
                    old.add(j)
            subsets[name]=dict(correct=len(got&wanted),wrong=len(wrong),
                missed=len(wanted-got),over_cap=len(out_of_cap),
                old=sum(s[0]=="blocks" and any(i in old for i in s[1:]) for s in got),
                evidence=list(offered.values()), infeasible=sorted(out_of_cap))
        out[id]=subsets
    return out

pins=json.loads((BASE/"pins.json").read_text())
gold=json.loads((BASE/"gold.json").read_text())
assert len(gold)==len(pins)==8 and sum(map(len,gold.values()))==14
rows=run(sorted(gold),gold,pins)
assert rows==run(reversed(sorted(gold)),gold,pins)
counts={k:{m:sum(r[k][m] for r in rows.values()) for m in ("correct","wrong","missed","over_cap","old")} for k in ("local","structured")}
print(json.dumps(dict(counts=counts,by_document=rows),sort_keys=True,separators=(",",":")))
