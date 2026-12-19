"""Reproduce with tokenizers==0.21.4: python experiment.py TOKENIZER_JSON."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import engine, prefix
from tokenizers import Tokenizer

PROFILES = ((12, 12, 10), (28, 28, 15), (36, 36, 20), (12, 38, 34))
SITES = ("Aljibe", "Taller", "Puerto", "Andén", "Pinar", "Cantera")


def fixtures():
    for s, site in enumerate(SITES):
        for p, (first, second, access) in enumerate(PROFILES):
            def row(i, text, field, work, stamp=9, signed=True, where=site):
                return SimpleNamespace(id=f'{site[:2]}-{p}-{i:03d}', text=text,
                    field=field, work=work, stamp=stamp, signed=signed, where=where)
            lead_a = row(0, "Primera orden: revisar los cuadros del turno.", "turno", "T1")
            lead_b = row(1, "Segunda orden: entregar las piezas antes de las diez.", "envío", "T2")
            do_a, do_b = ("Se anula", "Se adelanta") if (s+p)%2 else ("Se adelanta", "Se anula")
            a = row(2, f"{do_a} la revisión de cuadros. " + "Acta firmada por la jefa del turno y archivada tras la inspección. "*first, "turno", "T1")
            b = row(3, f"{do_b} la entrega de piezas. " + "Consta la conformidad del responsable de entregas en esta resolución. "*second, "envío", "T2")
            location = row(4, f"El acceso de la cuadrilla de {site} es por puerta seis. " + "Guía de circulación para vehículos, peatones y suministro de la zona. "*access, "acceso", "T3")
            wrong = row(5, "Se anula la revisión, pero en la otra obra.", "turno", "T1", where="Otra")
            unsigned = row(6, "Previsión nueva sin firma ni entrada en vigor.", "envío", "T2", stamp=10, signed=False)
            noise = [row(i, f"Parte rutinario {i}: " + "Se revisaron las mesas y el inventario general de los otros proyectos. "*(1+(i+s)%3), "otros", "T9") for i in range(7,512)]
            rng = random.Random(48710+s*8+p)
            tail = list(range(5,512))
            rng.shuffle(tail)
            yield site, p, [lead_a,lead_b,a,b,location,wrong,unsigned]+noise, [0,1,4]+tail+[2,3]


def run(pack, count, reverse=False):
    out=[]
    for site, profile, rows, order in fixtures():
        by_id={row.id:row for row in (reversed(rows) if reverse else rows)}
        canon=[by_id[row.id] for row in rows]
        query=prefix(f"{site}: ¿qué se decidió sobre revisar cuadros y entregar piezas? ¿Por dónde entra la cuadrilla?")
        choices=[]
        for i in (0,1):
            pri=canon[i]
            exact=[j for j in (2,3,5,6) if canon[j].work==pri.work and canon[j].field==pri.field and canon[j].where==pri.where and canon[j].signed and canon[j].stamp<=10]
            assert exact == [i+2]
            choices += exact
        def exact_pack(rank):
            fast,picked=pack(canon,rank,query,count,True)
            slow,other=pack(canon,rank,query,count,False)
            assert fast==slow and picked==other and fast[1]<=2000
            return set(picked), fast
        feasible,_=exact_pack(list(range(5)))
        arms={}
        for arm, head in (("flat",[0,1]),("reserve_one",[0,1]+choices[:1]),("reserve_both",[0,1]+choices),("protect_access",[0,1,4]+choices)):
            picked,packed=exact_pack(head + [i for i in order if i not in head])
            arms[arm]={"first":{0,2}<=picked,"second":{1,3}<=picked,"access":4 in picked,"all":set(range(5))<=picked,"tokens":packed[1],"ids":packed[2]}
        assert not any(v["all"] for v in arms.values()) or len(feasible)==5
        for v in arms.values():
            v["lost_any"]=any(arms["flat"][k] and not v[k] for k in ("first","second","access"))
        out.append({"site":site,"profile":profile,"feasible":len(feasible)==5,"arms":arms})
    return out


if __name__=="__main__":
    path=Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tok=Tokenizer.from_file(str(path))
    @lru_cache(maxsize=16384)
    def count(s):
        return len(tok.encode(s,add_special_tokens=False).ids)
    pack=engine(str(Path(__file__).resolve().parents[1]/"s5_arms.pinned.py"))
    rows=run(pack,count)
    assert rows==run(pack,count,True)
    fields=("first","second","access","all","lost_any")
    agg={}
    for row in rows:
        key=str(row["profile"])
        a=agg.setdefault(key,{"n":0,"feasible":0,"arms":{}})
        a["n"]+=1
        a["feasible"]+=row["feasible"]
        for name, result in row["arms"].items():
            a["arms"].setdefault(name,Counter()).update({f:result[f] for f in fields})
    print(json.dumps({"profiles":agg,"trace":rows},sort_keys=True,separators=(",",":")))
