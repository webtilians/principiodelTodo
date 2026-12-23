"""Shadow AMS: compare reversible deltas and standalone zlib on real revisions.
Inputs are two extant files at base/head of #305 and three added files at head.
No contents are embedded; capture UTF-8 repository files without edits.
Base 7ed54868315a75d2467933fd6f409bbfc9e9fb2b (suffix 0).
Head 8258267c5ee9578a8d603230a18ec72455babeb7 (suffix 1).
sensor = movil/ios/INFINITO/Sensors/PhotoHistory.swift
 display = movil/ios/INFINITO/App/PhotoHistoryView.swift
 visualdoc = movil/ios/VISUAL_MEMORY.md; visualcore = src/infinito3/visual_memory.py
 visualtests = tests/test_visual_memory_v3.py
 Save as <alias><suffix>.txt in the directory argument.
Raw frames and compressed frames each include the same five-byte envelope.
Budget applies only to compacted payload, not SQLite or runtime overhead.
"""
import json
from pathlib import Path
import random
import sys
import zlib
from collections import Counter

import ams_write_bounded_revision_pair as base
import ams_write_reversible_revision_delta as codec

NAMES=("sensor0","sensor1","display0","display1","visualdoc1","visualcore1","visualtests1")
def load(root):
    rows=[]
    for n in NAMES:
        origin=n[:-1]
        rows.append(dict(project=origin,source="PR305",id="new" if n.endswith("1") else "old",
                         revision="2" if n.endswith("1") else "1",
                         prev="old" if n in ("sensor1","display1") else None,
                         body=(root/(n+".txt")).read_bytes().decode("utf-8")))
    return rows

def framed(x,compress):
    raw=codec.wire(x)
    z=zlib.compress(raw)
    use=compress and len(z)<len(raw)
    b=z if use else raw
    return bytes([int(use)])+len(b).to_bytes(4,"big")+b

def package(rows,mode):
    packed=[]
    allow_delta=mode in ("delta","combined")
    allow_zip=mode in ("zlib","combined")
    for idx,row in enumerate(rows):
        frame=framed(row,allow_zip)
        orig=base.linked(row,rows[:idx]) if allow_delta else None
        if orig is not None:
            v=framed(codec.delta(orig,row),allow_zip)
            if len(v)<len(frame):frame=v
        packed.append(frame)
    payload=b"".join(packed)
    count=rem=0
    decoded=[]
    while rem<len(payload):
        flag=payload[rem]
        n=int.from_bytes(payload[rem+1:rem+5],"big")
        assert rem+n+5<=len(payload)
        b=payload[rem+5:rem+n+5]
        obj=json.loads(zlib.decompress(b) if flag else b)
        rem+=n+5
        if "delta" in obj:
            count+=1
            prev=base.linked(obj,decoded)
            assert prev is not None
            a,z,x=obj.pop("delta")
            prev=prev["body"]
            assert a+z<=len(prev)
            obj["body"]=prev[:a]+x+(prev[-z:] if z else "")
        decoded.append(obj)
    assert rem==len(payload) and decoded==rows
    return len(payload),count

def ingest(ordered,cap,mode):
    rows=[]
    for r in ordered:
        if package([r],mode)[0]>cap:continue
        rows.append(r)
        while package(rows,mode)[0]>cap:
            rows.pop(0)
    return {base.identity(x) for x in rows},package(rows,mode)

def run(root):
    rows=load(root)
    modes=("raw","delta","zlib","combined")
    snapshot={m:package(rows,m) for m in modes}
    report={}
    for frac in (12,18,24,30,50):
        cap=snapshot["raw"][0]*frac//100
        stats={m:Counter() for m in modes}
        for seed in range(12):
            # Valid chronology per file; independent documents can interleave.
            ordered=list(rows)
            random.Random(seed).shuffle(ordered)
            for p in ("display","sensor"):
                indices=sorted(i for i,row in enumerate(ordered) if row["project"]==p)
                short,late=sorted([ordered[i] for i in indices],key=lambda r:r["revision"])
                ordered[indices[0]],ordered[indices[1]]=short,late
            control,_=ingest(ordered,cap,"raw")
            zcontrol,_=ingest(ordered,cap,"zlib")
            for m,stat in stats.items():
                kept,(size,used)=ingest(ordered,cap,m)
                stat.update(retained=len(kept), lost_raw=len(control-kept),lost_zlib=len(zcontrol-kept),
                            gained_zlib=len(kept-zcontrol),deltas=used,bytes=size,
                            pairs=sum({(p,"PR305","old"),(p,"PR305","new")}<=kept for p in ("sensor","display")))
        report[str(frac)]=dict(cap=cap,modes=stats)
    return dict(full_bytes_and_deltas=snapshot,capacity=report)
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
