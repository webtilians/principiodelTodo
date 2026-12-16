"""Public development probe: edition + ordinal is not stable event identity.

Rows and query selectors are supplied, not parsed. Both structured arms can
scan the same vetted rows, and neither trusts a source filename as a timestamp.
"""
from collections import Counter
from datetime import datetime

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord

SANTA = "https://www.santamariadelparamo.es/es/node/16822"
SEV = ("https://www.dipusevilla.es/export/sites/diputacion-sevilla-corporativo/temas/deportes/"
       ".galleries/DOCUMENTOS-circuitos/Senderismo/normativa/"
       "Normativa-CP-SENDERISMO-26.-DIPUTACION-DE-SEVILLA.-A-fecha-de-14-10-26.pdf#page=1")
# ID, programme, number within that document, event key, date, is active.
ROWS = (
    ("omana", SANTA, 1, "ribera del omaña", "2026-03-14", True),
    ("boeza", SANTA, 2, "molinos del río boeza", "2026-04-11", True),
    ("isoba", SANTA, 3, "lago de isoba y hayedo tronisco", "2026-05-09", True),
    ("mar-before", SEV, 1, "marinaleda casilla de josé", "2026-02-01", False),
    ("lebrija", SEV, 1, "lebrija balsa de melendo", "2026-02-22", True),
    ("mar-after", SEV, 2, "marinaleda casilla de josé", "2026-03-15", True),
    ("brenes", SEV, 3, "brenes ruta del azahar", "2026-03-22", True),
    ("guardas-before", SEV, 5, "el castillo de las guardas minas del castillo", "2026-05-10", False),
    ("guardas-after", SEV, 5, "el castillo de las guardas minas del castillo", "2026-05-24", True),
)
# question, confirmed programme, ordinal/anchor, event if known, historical-anchor intent, required evidence
CASES = (
    ("Primera ruta de Santa María del Páramo 2026, ¿qué día figura?", SANTA, 1, None, False, ("omana",)),
    ("¿En qué fecha está la segunda ruta de Santa María en Ruta 2026?", SANTA, 2, None, False, ("boeza",)),
    ("Primera jornada activa de los senderos provinciales de Sevilla 2026", SEV, 1, None, False, ("lebrija",)),
    ("Segunda jornada del programa provincial de Sevilla 2026", SEV, 2, None, False, ("mar-after",)),
    ("¿A qué fecha movieron la primera jornada de Marinaleda, Casilla de José?", SEV, 1, "marinaleda casilla de josé", True, ("mar-before", "mar-after")),
    ("El Castillo de las Guardas: ¿qué fecha sustituyó a la aplazada quinta jornada?", SEV, 5, "el castillo de las guardas minas del castillo", True, ("guardas-before", "guardas-after")),
    ("¿Cuándo fue la primera ruta?", None, 1, None, False, ()),
    ("Primera ruta del calendario de Córdoba 2026", "Córdoba", 1, None, False, ()),
    ("¿Qué día queda para una primera jornada activa en Marinaleda?", SEV, 1, "marinaleda casilla de josé", False, ()),
    ("¿Cuándo sustituyeron la segunda jornada de Marinaleda?", SEV, 2, "marinaleda casilla de josé", True, ()),
    ("¿Dónde dejó Santa María 2026 su primera ruta de Lebrija?", SANTA, 1, "lebrija balsa de melendo", False, ()),
    ("Villanueva del Río y Minas municipio: ¿qué fecha tiene la segunda ruta?", "Villanueva", 2, None, False, ()),
)


def scoped(rows, scope, number, event, history, *, lookup):
    anchors = [r for r in rows if r[1] == scope and r[2] == number
               and (event is None or r[3] == event) and r[5] != history]
    if len(anchors) != 1:
        return ()
    old = anchors[0]
    if not history:
        return (old[0],)
    # Scope, exact event identity, active and strictly later; never infer from ordinal alone.
    after = [r for r in lookup(old) if r[1] == scope and r[3] == old[3] and r[5]
             and r[4] > old[4]]
    return (old[0], after[0][0]) if len(after) == 1 else ()


def evaluate(rows=ROWS):
    idx = {}
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        for r in rows:
            rid, source, number, event, date, active = r
            idx.setdefault((source, event), []).append(r)
            program = "Santa María del Páramo en Ruta" if source == SANTA else "Senderos provinciales de Sevilla"
            body = f"{program} 2026. Jornada ruta {number} {event}, fecha {date}."
            body += " Fila activa." if active else " Aplazada."
            db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, created_at=datetime(2026, 12, 16),
                                importance=.5, content=body), alone=True)
        counts = {}
        for q, scope, n, event, history, gold in CASES:
            k = 2 if history else 1
            r = [m.id for m in db.search(q, top_k=k, record_access=False)]
            # Compare evidence sets, not priority order in the hybrid response.
            out = {
                "hybrid": tuple(r),
                "scoped-ordinal": scoped(rows, scope, n, event, history,
                                         lookup=lambda a: [r for r in rows if r[2] == a[2]]),
                "scoped-flat": scoped(rows, scope, n, event, history, lookup=lambda _: rows),
                "scoped-edge": scoped(rows, scope, n, event, history, lookup=lambda a: idx[a[1], a[3]]),
            }
            for name, result in out.items():
                counts.setdefault(name, Counter()).update(
                    good=int(bool(gold) and set(result) == set(gold)),
                    abstain=int(not gold and not result),
                    wrong=int(bool(result) and set(result) != set(gold)),
                    missed=int(bool(gold) and not result),
                )
        return counts
    finally:
        db.close()


if __name__ == "__main__":
    print({k: dict(v) for k, v in evaluate().items()})
