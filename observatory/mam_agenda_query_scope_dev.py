"""Measure the gap between a supplied selector and a bounded raw-query selector."""
from collections import Counter
from datetime import datetime
import re

from observatory.mam_agenda_renumbering_dev import (
    ROWS, SANTA, SEV, HashEmbeddingProvider, MemoryKind, MemoryRecord,
    SQLiteCognitiveMemoryStore, scoped,
)
from observatory.mam_agenda_scope_probe_dev import words

PROGRAMS = {
    "santa maria en ruta": SANTA,
    "senderos provinciales de sevilla": SEV,
}
HISTORY = ("a que fecha se movio", "que fecha sustituyo", "cuando reprogramaron")
ORDINAL = re.compile(r"\b(?:(primera|segunda|tercera|quinta) (?:ruta|jornada)|(?:ruta|jornada) ([1-9][0-9]?))\b")
ORDS = {"primera": 1, "segunda": 2, "tercera": 3, "quinta": 5}
FILLERS = frozenset("a al activa cuando cual de del dia el en era esta fecha figura la las los para por que se quedo vigente".split())
# Event names are from the rows, not query-specific abbreviations.
EVENTS = tuple(sorted({" ".join(words(r[3])): r[3] for r in ROWS}.items()))
CASES = (
    ("Santa María en Ruta 2026: ¿en qué fecha figura la primera ruta?", None, ("omana",)),
    ("¿Qué día quedó la ruta 2?", SANTA, ("boeza",)),
    ("Senderos provinciales de Sevilla 2026: ¿cuál era la primera jornada activa?", None, ("lebrija",)),
    ("¿Qué fecha figura para la jornada 2?", SEV, ("mar-after",)),
    ("¿A qué fecha se movió la primera jornada de Marinaleda Casilla de José?", SEV, ("mar-before", "mar-after")),
    ("¿Qué fecha sustituyó a la quinta jornada de El Castillo de las Guardas Minas del Castillo?", SEV,
     ("guardas-before", "guardas-after")),
    ("Tras correrse de día, ¿para cuándo dejaron la primera jornada de Marinaleda?", SEV, ("mar-before", "mar-after")),
    ("¿Qué día figura para la excursión dos?", SANTA, ("boeza",)),
    ("¿Qué fecha tiene la ruta 2?", None, ()),
    ("¿Qué día figura para la ruta 2 de Córdoba?", SEV, ()),
    ("En Córdoba, ¿qué día figura para la ruta 2?", SANTA, ()),
    ("Senderos provinciales de Sevilla 2025: primera jornada activa", SEV, ()),
    ("Ruta 2 y ruta 3, ¿qué día figura?", SANTA, ()),
    ("Santa María en Ruta 2026 y senderos provinciales de Sevilla 2026: ruta 2", SEV, ()),
    ("¿Qué fecha figura para la primera jornada de Marinaleda Casilla de José?", SEV, ()),
    ("¿Qué día queda para ruta 2 el próximo año?", SANTA, ()),
    ("¿El 11 de abril es la fecha de ruta 1?", SANTA, ()),
    ("Santa María en Ruta: ¿qué fecha figura para la ruta 2?", None, ()),
)


def extract(question, confirmed=None, *, strict=True):
    s = " ".join(words(question))
    explicit = [(p, src) for p, src in PROGRAMS.items() if re.search(rf"\b{p}\b", s)]
    year = set(re.findall(r"\b(?:19|20)[0-9]{2}\b", s))
    if len(explicit) > 1 or (year and year != {"2026"}):
        return ()
    if explicit and year:
        programme = explicit[0][1]
    elif confirmed in PROGRAMS.values() and (not explicit or explicit[0][1] == confirmed):
        programme = confirmed
    else:
        return ()
    matches = tuple(ORDINAL.finditer(s))
    if len(matches) != 1:
        return ()
    word, n = matches[0].groups()
    number = int(n) if n else ORDS[word]
    history = next((cue for cue in HISTORY if s.startswith(cue + " ")), None)
    matched = [(p, key) for p, key in EVENTS if re.search(rf"\b{re.escape(p)}\b", s)]
    if len(matched) > 1:
        return ()
    event = matched[0][1] if matched else None
    if history and not event:
        return ()
    residue = s
    for p in ([x[0] for x in explicit] + [x[0] for x in matched]
              + [matches[0][0]] + ([history] if history else []) + list(year)):
        residue = re.sub(rf"\b{re.escape(p)}\b", " ", residue, count=1)
    if strict and set(residue.split()) - FILLERS:
        return ()
    return scoped(ROWS, programme, number, event, bool(history), lookup=lambda _: ROWS)


def evaluate_text():
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        for rid, source, n, event, date, active in ROWS:
            name = next(p for p, uri in PROGRAMS.items() if uri == source)
            content = f"{name} 2026. Jornada ruta {n}. {event}. {date}. {'Activa' if active else 'Aplazada'}"
            db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, created_at=datetime(2026, 12, 16),
                                importance=.5, content=content), alone=True)
        results = {key: Counter() for key in (False, True, "hybrid")}
        for text, session, expected in CASES:
            k = 2 if any(marker in text.lower() for marker in ("movió", "sustituyó", "correrse")) else 1
            query = text
            if session:
                query += " " + next(p for p, src in PROGRAMS.items() if src == session) + " 2026"
            for key, result in ((False, extract(text, session, strict=False)),
                                (True, extract(text, session)),
                                ("hybrid", tuple(r.id for r in db.search(query, top_k=k, record_access=False)))):
                same = set(result) == set(expected)
                results[key].update(good=int(bool(expected) and same), abstain=int(not expected and not result),
                                    wrong=int(bool(result) and not same), missed=int(bool(expected) and not result))
    finally:
        db.close()
    return {key: dict(value) for key, value in results.items()}


if __name__ == "__main__":
    print(evaluate_text())
    for query, session, wanted in CASES:
        got = extract(query, session)
        if got != wanted:
            print(query, got, wanted)
