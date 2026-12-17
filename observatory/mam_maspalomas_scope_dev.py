"""DEV2 transfer on explicit public municipal clauses, not a legal resolver."""
from collections import Counter
from dataclasses import dataclass
import json

BASE = "https://www.maspalomas.com/images/stories/documents/TablonAnuncios/Anuncios/2026/"
SOURCES = {
    "bases": BASE+"20261113_VyO_ANUNCIO_DE_PUBLICACION_DE_BASES_FOOD_TRUCKS_2026_EADB33F_new.pdf",
    "list": BASE+"20261204_ME_ANUNCIO_APROBACION_LISTA_PROVISIONAL_ADMITIDOS_Y_EXCLUIDOS_FOOD_TRUCKS_2026.pdf",
    "new": BASE+"20261215_ME_ANUNCIO_APROBACION_NUEVAS_CONDICIONES.PDF",
}


@dataclass(frozen=True)
class Clause:
    rid: str
    document: str
    page: int
    visible: int  # date cutoff expressed as YYYYMMDD, no precise time claim
    round: str
    field: str
    value: str

    @property
    def url(self):
        return f"{SOURCES[self.document]}#page={self.page}"


CLAUSES=(
    Clause("o-drive","bases",5,20261210,"original","propulsion","obligatoria"),
    Clause("o-grill","bases",5,20261210,"original","parrilla","al menos una de cuatro"),
    Clause("o-total","bases",2,20261210,"original","cupos","cuatro del evento"),
    Clause("o-deadline","list",3,20261210,"original","plazo","cinco días naturales"),
    Clause("o-dates","list",3,20261210,"original","fechas","14–18 de noviembre"),
    Clause("n-drive","new",11,20261217,"vacantes","propulsion","no obligatoria"),
    Clause("n-grill","new",11,20261217,"vacantes","parrilla","al menos una de cuatro"),
    Clause("n-total","new",11,20261217,"vacantes","cupos","hasta tres vacantes"),
    Clause("n-deadline","new",11,20261217,"vacantes","plazo","dos días hábiles"),
    Clause("n-file","new",11,20261217,"vacantes","expedientes","nueva solicitud"),
    Clause("n-retro","new",11,20261217,"vacantes","retroactividad","sin retroactividad"),
)
CASES=(
    ("original",20261210,"propulsion","obligatoria",{"o-drive"}),
    ("original",20261217,"propulsion","obligatoria",{"o-drive"}),
    ("vacantes",20261217,"propulsion","no obligatoria",{"n-drive"}),
    ("original",20261217,"parrilla","al menos una de cuatro",{"o-grill"}),
    ("vacantes",20261217,"parrilla","al menos una de cuatro",{"n-grill"}),
    ("original",20261217,"cupos","cuatro del evento",{"o-total"}),
    ("vacantes",20261217,"cupos","hasta tres vacantes",{"n-total"}),
    ("original",20261217,"plazo","cinco días naturales",{"o-deadline"}),
    ("vacantes",20261217,"plazo","dos días hábiles",{"n-deadline"}),
    ("original",20261217,"fechas","14–18 de noviembre",{"o-dates"}),
    ("vacantes",20261217,"fechas","desconocido",set()),
    ("vacantes",20261217,"expedientes","nueva solicitud",{"n-file"}),
    ("vacantes",20261217,"retroactividad","sin retroactividad",{"n-retro"}),
    ("vacantes",20261210,"propulsion","desconocido",set()),
    ("",20261217,"cupos","ambiguo",{"o-total","n-total"}),
    ("",20261217,"parrilla","al menos una de cuatro",{"o-grill","n-grill"}),
)


def choose(clauses, scope, cutoff, field, arm):
    seen=[r for r in clauses if r.visible<=cutoff]
    ranking=lambda r:(r.visible,r.document,r.rid)
    if arm=="newest-document" and seen:
        latest=max(seen,key=ranking)
        seen=[r for r in seen if r.document==latest.document]
    field_only=[r for r in seen if r.field==field]
    if arm=="scoped":
        field_only=[r for r in field_only if not scope or scope==r.round]
    if not field_only:
        return "desconocido",set()
    if arm=="scoped" and not scope:
        values={}
        for r in sorted(field_only,key=ranking):
            values[r.round]=r
        distinct={r.value for r in values.values()}
        return ("ambiguo" if len(distinct)>1 else next(iter(distinct)),
                {r.rid for r in values.values()})
    best=max(field_only,key=ranking)
    return best.value,{best.rid}


def evaluate():
    summaries={arm:Counter(exact=0,wrong_scope=0) for arm in ("newest-document","field-only","scoped")}
    by_id={r.rid:r for r in CLAUSES}
    for scope,cutoff,field,val,ids in CASES:
        for order in (CLAUSES,CLAUSES[::-1]):
            for arm,c in summaries.items():
                answer,refs=choose(order,scope,cutoff,field,arm)
                assert len(refs)<=2 and all(by_id[r].visible<=cutoff for r in refs)
                c["exact"]+=(answer,refs)==(val,ids)
                c["wrong_scope"]+=bool(scope) and any(by_id[r].round!=scope for r in refs)
    return {"runs_per_arm":len(CASES)*2,"arms":summaries}


if __name__=="__main__":
    print(json.dumps(evaluate(),sort_keys=True,indent=2))
