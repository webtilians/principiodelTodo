"""Bounded ordinal binding before date extraction; one known edition only."""
from collections import Counter
import re
from datetime import datetime
from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_agenda_scope_probe_dev import ROWS, WALKS, match_label, words

ORD = {k: i for i, k in enumerate((
    "primera segunda tercera cuarta quinta sexta septima octava novena decima "
    "undecima duodecima decimotercera decimocuarta decimoquinta decimosexta").split(), 1)}
ORD.update(primer=1, primero=1, segundo=2, tercer=3, tercero=3)
O = "|".join(sorted(ORD, key=len, reverse=True))
POS = re.compile(rf"\b({O}) (?:paseo|jornada)\b|\b(?:paseo|jornada) (?:numero )?(\d{{1,2}})\b")

# New question wording; same five labeled table rows, not unseen documents.
QUERIES = (
    ("¿A qué fecha pasó el primer paseo de Bellavista?", "bellavista"),
    ("¿Tienes el nuevo día del paseo número 2 por Triana?", "triana"),
    ("¿Se movió el tercer paseo, el de Casco Antiguo?", "casco"),
    ("¿Se aplazó el paseo 11?", "bellavista-2"),
    ("¿Hay cambio para la jornada 12 de Los Remedios?", "triana-2"),
    ("¿Qué día queda para el paseo de Triana?", None),
    ("¿Se cambió el primer paseo de Triana?", None),
    ("¿Se movió el paseo 11 de Casco Antiguo?", None),
    ("¿Cambió el paseo 12 y el paseo 2?", None),
    ("¿Se aplazó el paseo número 8?", None),
    ("¿Y para el de Bellavista?", None),
    ("¿Nueva fecha del primer paseo de Málaga?", None),
    ("¿Nueva fecha del paseo 11 en Córdoba?", None),
    ("¿Se movió el primer paseo de Bellavista en 2025?", None),
)


def select(question, rows, *, edition):
    if not rows or any(r[1] != WALKS or r[2] != edition for r in rows):
        return None
    s = " ".join(words(question))
    years = set(re.findall(r"\b(?:19|20)[0-9]{2}\b", s))
    positions = POS.findall(s)
    if (years and years != {str(edition)}) or len(positions) != 1:
        return None
    word, number = positions[0]
    position = ORD[word] if word else int(number)
    qwords = set(s.split())
    index, claims = [], set()
    for r in rows:
        term, _, *district = words(r[3])
        # Ignore articles (e.g. Los Remedios); never invent an alias.
        names = set(district) - {"la", "los", "de", "el"}
        claims.update(names & qwords)
        index.append((ORD.get(term), names, r))
    matches = [r for key, names, r in index if key == position and claims <= names]
    return matches[0] if len(matches) == 1 else None


def evaluate():
    rows = tuple(r for r in ROWS if r[1] == WALKS)
    summary = {}
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    with_ids = {r[0]: r for r in rows}
    try:
        for rid, _, _, label, block in rows:
            db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, importance=.5,
                                content=f"{label}. {block}", created_at=datetime(2026, 12, 16)), alone=True)
        hybrid = {q: [r.id for r in db.search(q, top_k=1, record_access=False)] for q, _ in QUERIES}
    finally:
        db.close()

    def first(q, _):
        return with_ids[hybrid[q][0]] if hybrid[q] else None

    for key, resolver in (("hybrid", first),
        ("complete-label", match_label), ("ordinal", lambda q, r: select(q, r, edition=2018)),
    ):
        count, result = Counter(), []
        for q, expected in QUERIES:
            found = resolver(q, rows)
            got = found[0] if found else None
            count["resolved_correctly"] += bool(expected and got == expected)
            count["abstained_correctly"] += expected is None and got is None
            count["wrong_binding"] += got is not None and got != expected
            result.append((q, got, expected))
        summary[key] = (count, result)
    return summary
