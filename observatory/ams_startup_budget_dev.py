"""Selection-only probe: no storage writes and no real personal records."""
from collections import Counter
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class Note:
    rid: str
    scope: str
    category: str
    known: int
    expires: int
    body: str
    source: str = "fixture://notes"
    accepted: bool = True

    def wire(self):
        return json.dumps([self.rid,self.source,self.scope,self.category,self.known,
                           self.expires,self.accepted,self.body],ensure_ascii=False,
                          separators=(",",":")).encode()+b"\n"


NOTES = (
    Note("id","global","identity",1,99,"Preferencia estable: responder brevemente en español."),
    Note("a-old","A","decision",2,4,"Proyecto A: decisión vigente entonces. El lanzamiento sería en el recinto interior."),
    Note("a-now","A","decision",4,99,"Proyecto A: decisión aceptada. El lanzamiento se traslada al espacio exterior."),
    Note("a-next","A","pending",5,99,"Proyecto A: tarea abierta. Verificar el permiso para el lanzamiento exterior."),
    Note("a-proposal","A","decision",6,99,"Proyecto A: propuesta de decisión de lanzamiento en recinto cubierto; sigue pendiente.",accepted=False),
    Note("a-future","A","decision",8,99,"Proyecto A: decisión de lanzamiento en sala cerrada, publicada después de la consulta."),
    Note("a-tech","A","topic",1,99,"Proyecto A: el archivo de migración se valida con la suma SHA-256 del archivo original."),
    Note("a-detail","A","topic",1,99,"Proyecto A: para la migración conservar el manifiesto con las rutas relativas de archivos."),
    Note("a-old-task","A","pending",2,5,"Proyecto A: tarea cerrada. Revisar la entrega del primer lanzamiento interior."),
    Note("b-now","B","decision",5,99,"Proyecto B: decisión aceptada sobre lanzamiento, mantener el recinto interior."),
    Note("b-tech","B","topic",3,99,"Proyecto B: la migración usa una lista de rutas absolutas y una suma de comprobación distinta."),
    Note("p-secret","private","decision",6,99,"Otro ámbito no permitido: decisión de lanzamiento y permiso para el evento."),
)
# Explicit states and project scopes are lookup arguments, not labels predicted by a model.
CASES = (
    ("resume","A",6,"retomo proyecto A lanzamiento decisión permiso tarea",{"id","a-now","a-next"}),
    ("resume","A",3,"retomo proyecto A lanzamiento decisión",{"id","a-old","a-old-task"}),
    ("resume","B",6,"retomo proyecto B lanzamiento decisión",{"id","b-now"}),
    ("topic","A",6,"verificar migración archivo original suma",{"a-tech"}),
    ("topic","A",6,"migración manifiesto rutas relativas y suma de validación",{"a-tech","a-detail"}),
    ("topic","B",6,"migración rutas absolutas",{"b-tech"}),
    ("history","A",3,"decisión lanzamiento recinto interior",{"a-old"}),
    ("topic","A",6,"decisión lanzamiento aprobado exterior",{"a-now"}),
    ("topic","A",6,"tarea pendiente validar permiso lanzamiento",{"a-next"}),
    ("topic","C",6,"decisión lanzamiento permiso recinto",set()),
)


def allowed(n, scope, at):
    return n.scope in ("global",scope) and n.known<=at<n.expires and n.accepted


def tokenize(value):
    return set(re.findall(r"\w+", value.lower()))


def select(rows, intent, scope, at, q, cap, arm):
    tokens=tokenize(q)
    eligible=rows if arm=="flat" else [n for n in rows if allowed(n,scope,at)]
    ranked=sorted(eligible,key=lambda n:(-len(tokens&tokenize(n.body)),-n.known,n.rid))
    prefix=[]
    if arm=="always" or (arm=="adaptive" and intent=="resume"):
        for category in ("identity","decision"):
            match=next((n for n in ranked if n.category==category),None)
            if match:
                prefix.append(match)
    kept=[]
    used=0
    for n in (*prefix,*ranked):
        size=len(n.wire())
        if n not in kept and used+size<=cap:
            kept.append(n)
            used+=size
    return kept,used


def evaluate():
    out={}
    for intent,scope,at,q,wanted in CASES:
        for rows in (NOTES,NOTES[::-1]):
            for cap in (300,460):
                reference, _ = select(rows,intent,scope,at,q,cap,"flat-valid")
                best={n.rid for n in reference}&wanted
                for arm in ("flat","flat-valid","always","adaptive"):
                    kept,size=select(rows,intent,scope,at,q,cap,arm)
                    assert size<=cap
                    found={n.rid for n in kept}&wanted
                    out.setdefault(f"{cap}-{intent}-{arm}",Counter()).update(
                        cases=1,expected=len(wanted),evidence=len(found),complete=wanted==found,
                        invalid=sum(not allowed(n,scope,at) for n in kept),
                        lost=len(best-found),gained=len(found-best),bytes=size)
    return out


if __name__=="__main__":
    print(json.dumps(evaluate(),sort_keys=True,indent=2))
