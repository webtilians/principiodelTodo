"""python s6_spans/replay.py PINNED_GPT2_TOKENIZER_JSON (tokenizers 0.21.4)."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import engine, prefix
from tokenizers import Tokenizer


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    place: str
    field: str
    work: str
    date: int = 18
    issuer: str = "Secretaría"


@dataclass(frozen=True)
class Pointer:
    checksum: str
    start: int
    end: int
    kind: str = "resolución"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def pointer(record, phrase):
    raw=record.text.encode()
    s=raw.index(phrase.encode())
    return Pointer(checksum(raw),s,s+len(phrase.encode()))


def resolve(record, ref, lead, cutoff):
    raw=record.text.encode()
    if (ref.checksum!=checksum(raw) or ref.kind!="resolución"
       or record.issuer!="Secretaría" or record.date>cutoff
       or (record.place,record.field,record.work)!=(lead.place,lead.field,lead.work)
       or not 0<=ref.start<ref.end<=len(raw)):
        return None
    try:
        # Validate both boundaries, even when the slice happens to be empty.
        raw[:ref.start].decode("utf-8")
        raw[:ref.end].decode("utf-8")
        return raw[ref.start:ref.end].decode("utf-8")
    except UnicodeDecodeError:
        return None


MODES=("clean","quote","stale","wrong_field","bad_utf8","late")
SITES=("Marisma","Pinar","Puerto","Fuente")


def fixtures():
    for m, mode in enumerate(MODES):
        for j, site in enumerate(SITES):
            def row(i, text, field, work):
                return Record(f"{site[:2]}-{m}-{i:03d}",text,site,field,work)
            a=row(0,f"{site}: inspección de la rampa.","seguridad","R5")
            b=row(1,f"{site}: retirada del lote de válvulas.","suministro","V3")
            access=row(2,"El equipo entra por la puerta norte y llama al timbre marcado con el número siete. "+
                       "Esta guía regula los accesos del personal y los horarios de las áreas de carga. "*(24+j), "acceso","A4")
            gold_a="Se cancela la inspección de la rampa y se suspende su convocatoria."
            gold_b=("Se adelanta la retirada del lote de válvulas al jueves a las doce." if mode=="quote"
                    else "Se cancela la retirada del lote de válvulas hasta nuevo aviso.")
            pad="Al margen del apartado operativo se deja constancia del historial administrativo, anexos y distribución documental. "
            raw_a=row(3,"Edición pública. "+pad*(34+j)+gold_a,"seguridad","R5")
            wrong_quote="Se cancela la retirada del lote de válvulas, según la propuesta citada y rechazada."
            intro="Cita histórica que no forma parte de lo resuelto. "+wrong_quote+" " if mode=="quote" else ""
            raw_b=row(4,"Ámbito: "+site+". "+intro+pad*(34+j)+gold_b,"suministro","V3")
            pa,pb=pointer(raw_a,gold_a),pointer(raw_b,gold_b)
            if mode=="stale":
                raw_b=replace(raw_b,text=raw_b.text+" Acta corregida y sustituida.")
            elif mode=="wrong_field":
                raw_b=replace(raw_b,field="acceso")
            elif mode=="bad_utf8":
                mark=raw_b.text.encode().index("Á".encode())
                pb=replace(pb,start=mark+1)
            elif mode=="late":
                raw_b=replace(raw_b,date=19)
            noise=[row(i,"Registro rutinario: se revisó el inventario general de expedientes de otros sectores. "*(1+(i+j)%3),"ajeno","X9") for i in range(5,512)]
            order=list(range(5,512))
            random.Random(58291+m*16+j).shuffle(order)
            yield mode,site,[a,b,access,raw_a,raw_b]+noise,[0,1,2,3,4]+order,(pa,pb),(gold_a,gold_b)


def run(pack,count,reverse=False):
    results=[]
    for mode,site,rows,order,refs,gold in fixtures():
        mapping={row.id:row for row in (reversed(rows) if reverse else rows)}
        rows=[mapping[r.id] for r in rows]
        query=prefix(f"{site}: ¿Qué cambió en la inspección y en la retirada? ¿Por dónde se entra?")
        needed_b=mode in {"clean","quote"}
        arms={}
        for arm in ("full","naive","verified"):
            cand=list(rows)
            actual={}
            excluded=set()
            for i,ref,clause in zip((3,4),refs,gold):
                src=rows[i]
                if arm=="naive":
                    import re
                    snippet=re.search(r"Se (?:cancela|adelanta)[^.]+\.",src.text).group()
                    representation=snippet
                else:
                    snippet=resolve(src,ref,rows[i-3],18)
                    if snippet is None:
                        excluded.add(i)
                        continue
                    representation=(src.text if arm=="full" else
                        f"{snippet} [fuente={src.id};sha256={ref.checksum};bytes={ref.start}:{ref.end}]")
                actual[i]=snippet
                cand[i]=replace(src,text=representation)
            rank=[i for i in order if i not in excluded]
            p,ids=pack(cand,rank,query,count,True)
            q,other=pack(cand,rank,query,count,False)
            assert p==q and ids==other and p[1]<=2000 and {0,1,2}<=set(ids)
            present=set(ids)
            correct_a=3 in present and actual[3]==gold[0]
            correct_b=(4 in present and actual[4]==gold[1]) if needed_b else 4 not in present
            false_b=4 in present and (not needed_b or actual[4]!=gold[1])
            arms[arm]=dict(a=correct_a,b=correct_b,access=2 in present,
                all=correct_a and correct_b,false_b=false_b,tokens=p[1],ids=p[2],
                literal_b=actual.get(4) if 4 in present else None)
        results.append(dict(mode=mode,site=site,arms=arms))
    return results


def main():
    path=Path(sys.argv[1])
    assert checksum(path.read_bytes())=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    tok=Tokenizer.from_file(str(path))
    @lru_cache(maxsize=16384)
    def count(s):
        return len(tok.encode(s,add_special_tokens=False).ids)
    pack=engine(str(Path(__file__).resolve().parents[1]/"s5_arms.pinned.py"))
    rows=run(pack,count)
    assert rows==run(pack,count,True)
    by={}
    total={}
    for row in rows:
        mode=by.setdefault(row["mode"],{})
        for name,val in row["arms"].items():
            stats={k:val[k] for k in ("a","b","access","all","false_b")}
            mode.setdefault(name,Counter()).update(stats)
            total.setdefault(name,Counter()).update(stats)
    print(json.dumps({"total":total,"by_mode":by,"trace":rows},sort_keys=True,ensure_ascii=False,separators=(",",":")))


if __name__=="__main__":
    main()
