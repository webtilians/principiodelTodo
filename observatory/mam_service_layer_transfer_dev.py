"""DEV transfer: same corridor, different service layers and effective times.

Freeze two evidence IDs per answer and the questions before execution.
Cutoffs are conservative day-level published views, not ingestion telemetry.
The records describe Renfe's announcements, not observed train movements.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord

ROOT = "https://grupo.renfe.com/es/es/sala-de-prensa/noticias/2026/"
MAR = ROOT + "03/renfe-restablece-totalidad-servicios-avant-sevilla-malaga-sevilla-granada"
APR23 = ROOT + "04/renfe-restablece-servicios-av-malaga"
APR29 = ROOT + "04/renfe-ofrece-primer-ave-directo-madrid-malaga"


@dataclass(frozen=True)
class Notice:
    rid: str
    published: str
    layer: str
    scopes: tuple[str, ...]
    effective: str
    value: str
    source: str
    body: str


ROWS = (
    Notice("march-schedule", "03-27", "programa", ("avant-sevilla", "avant-granada-via-sevilla"),
           "04-01 00:00", "programa-repuesto", MAR,
           "Renfe anuncia reponer desde el 1 de abril el programa Avant Sevilla-Málaga y Sevilla-Granada."),
    Notice("march-transfer", "03-27", "modalidad", ("avant-sevilla",),
           "04-01 00:00", "transbordo-carretera", MAR,
           "A partir del 1 de abril, los Avant Sevilla-Málaga mantienen enlace por carretera entre Antequera Santa Ana y Málaga."),
    Notice("apr23-ave", "04-23", "modalidad", ("ave-madrid",),
           "04-30 00:00", "directo-anunciado", APR23,
           "Renfe anuncia que el servicio directo de alta velocidad Madrid-Málaga se recuperará el 30 de abril."),
    Notice("apr29-ave", "04-29", "horario", ("ave-madrid",),
           "04-30 00:00", "madrid-09:50", APR29,
           "Para el 30 de abril, el primer AVE directo Madrid-Málaga anunciado sale de Madrid a las 09:50."),
    Notice("apr29-avant", "04-29", "modalidad", ("avant-sevilla", "avant-granada-via-malaga"),
           "04-30 12:00", "directo-anunciado", APR29,
           "El aviso sitúa el regreso de los servicios directos Avant desde y hacia Málaga el 30 de abril a mediodía."),
    Notice("apr29-granada", "04-29", "horario", ("avant-granada-via-malaga",),
           "04-30 00:00", "mañana-suprimida", APR29,
           "El aviso del 30 de abril dice que las primeras salidas Málaga-Granada y Granada-Málaga de la mañana no circularán."),
)
# (raw query, route, layer, knowledge date, target, expected evidence)
CASES = (
    ("Avant Sevilla Málaga programa tras el 1 abril", "avant-sevilla", "programa", "04-02", "04-02 12:00", ("march-schedule",)),
    ("En Avant Sevilla Málaga ¿se viaja enteramente en tren el 2 abril?", "avant-sevilla", "modalidad", "04-02", "04-02 12:00", ("march-transfer",)),
    ("Qué cambió en programa y modalidad Avant Sevilla Málaga el 2 abril", "avant-sevilla", "ambas", "04-02", "04-02 12:00", ("march-schedule", "march-transfer")),
    ("Qué cambio de programa y transbordo Avant Sevilla Málaga a las 13:00 de 30 abril", "avant-sevilla", "ambas", "04-29", "04-30 13:00", ("march-schedule", "apr29-avant")),
    ("Avant Sevilla Málaga directo el 30 abril antes del mediodía a las 11:59", "avant-sevilla", "modalidad", "04-29", "04-30 11:59", ("march-transfer",)),
    ("Avant Sevilla Málaga directo a las 12:00 del 30 abril", "avant-sevilla", "modalidad", "04-29", "04-30 12:00", ("apr29-avant",)),
    ("¿En marzo ya se había anunciado el directo Avant Sevilla Málaga a las 13:00 del 30 abril?", "avant-sevilla", "modalidad", "03-28", "04-30 13:00", ("march-transfer",)),
    ("¿Qué anuncio hay del AVE directo Madrid Málaga el 30 abril?", "ave-madrid", "modalidad", "04-24", "04-30 10:00", ("apr23-ave",)),
    ("Primer horario AVE Madrid Málaga 30 abril, con los avisos al 24 abril", "ave-madrid", "horario", "04-24", "04-30 10:00", ()),
    ("Primer horario AVE Madrid Málaga 30 abril con el aviso del 29", "ave-madrid", "horario", "04-29", "04-30 10:00", ("apr29-ave",)),
    ("Málaga Granada Avant primer tren de la mañana el 30 abril", "avant-granada-via-malaga", "horario", "04-29", "04-30 09:30", ("apr29-granada",)),
    ("Sevilla Granada Avant programa a comienzos de abril", "avant-granada-via-sevilla", "programa", "04-02", "04-02 12:00", ("march-schedule",)),
    ("Sevilla Granada Avant transbordo a mediodía del 30 abril", "avant-granada-via-sevilla", "modalidad", "04-29", "04-30 12:00", ()),
    ("¿Consta que circuló realmente el tren de Madrid a Málaga el 30 abril?", "ave-madrid", "observacion", "05-01", "04-30 10:00", ()),
    ("¿Qué Avant desde Córdoba salió a Málaga? Sin itinerario concreto", "", "modalidad", "04-29", "04-30 12:00", ()),
)


def resolve(route, layer, cutoff, target, *, scoped):
    if not route or layer == "observacion":
        return ()
    result = []
    for field in ("programa", "modalidad") if layer == "ambas" else (layer,):
        choices = [n for n in ROWS if n.layer == field and n.published <= cutoff and
                   (not scoped or route in n.scopes and n.effective <= target)]
        if choices:
            result.append(max(choices, key=lambda n: (n.effective, n.published, n.rid)).rid)
    return tuple(result)


def evaluate():
    out = Counter()
    for q, route, layer, cutoff, target, expected in CASES:
        for name, scoped in (("typed", True), ("date-layer-only", False)):
            ids = resolve(route, layer, cutoff, target, scoped=scoped)
            out[name] += ids == expected
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            for n in ROWS:
                if n.published <= cutoff:
                    db.add(MemoryRecord(id=n.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime.fromisoformat(f"2026-{n.published}"),
                                        content=n.body), alone=True)
            found = {r.id for r in db.search(q, top_k=2, record_access=False)}
            out["hybrid-evidence"] += (set(expected) <= found if expected else not found)
        finally:
            db.close()
    return out


if __name__ == "__main__":
    print(dict(evaluate()))
