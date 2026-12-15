"""Verbatim small BOE excerpts and explicit diagnostic gold controls."""
from datetime import datetime
from uuid import NAMESPACE_URL, uuid5

import pytest

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_semantic_dev1b import extract_combined
from observatory.mam_sqlite_dev1 import Grant, extract, retrieve

SCOPE = ("fixture", "spanish", "decision")
OTHER = ("fixture", "spanish", "different")
END = datetime.fromisoformat("2026-01-03T00:00+00:00")
DATE = "2026-01-02T08:00Z"

PUBLIC = [
    ('Hasta las 17:30 horas del 13 de mayo de 2025, debe decir: Hasta las 17:30 horas del 27 de mayo de 2025.', "mayo-13", "mayo-27"),
    ('Donde dice "Hasta las 23:59 horas del 25 de septiembre de 2025" debe decir "Hasta las 23:59 horas del 15 de octubre de 2025".', "septiembre-25", "octubre-15"),
    ('En la página 62318, donde dice: «20 Días Naturales», debe decir: «20 Días Habiles».', "naturales", "habiles"),
    ('donde dice: «... en el ejercicio 2024.», debe decir: «... en el ejercicio 2025.».', "2024", "2025"),
]
CLASHES = [
    ("El turno empieza en el almacén, como quedamos.", "El turno arranca en recepción, sin excepciones."),
    ("El jueves la puerta que abrimos es la de arriba.", "El jueves solo se abre la de abajo."),
    ("El horario que vale es el de las nueve.", "El horario confirmado es a las diez."),
    ("La última versión se entrega en papel.", "La entrega es digital; no se acepta papel."),
]
NEGATIVES = [
    ("¿Cambiamos la entrega a mañana?", "question"),
    ("Podríamos dejar la entrega para mañana, aún no está decidido.", "proposal"),
    ("Alguien dijo que mañana abrían, pero nadie lo verificó.", "untrusted"),
    ("Para la sede norte, el horario es a las nueve.", "other_scope"),
]


def run(texts, extractor=extract, *, qualifier="trusted"):
    store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    grants = {}
    try:
        for i, text in enumerate(texts):
            key = str(uuid5(NAMESPACE_URL, f"mam-natural-dev:{i}"))
            store.add(MemoryRecord(id=key, content=text, kind=MemoryKind.EPISODIC,
                                   importance=0.5, created_at=datetime(2026, 1, 1)), alone=True)
            grants[key] = Grant(OTHER if qualifier == "other_scope" else SCOPE,
                                True, qualifier != "untrusted", proposal=qualifier == "proposal")
        return retrieve(store, texts[0], SCOPE, grants, as_of=END, known_at=END,
                        directed=True, guarded_successors=True, check_siblings_when_full=True,
                        candidate_limit=3, extractor=extractor)
    finally:
        store.close()


@pytest.mark.parametrize("line,old,new", PUBLIC)
def test_raw_public_correction_is_missed_but_structured_control_is_resolved(line, old, new):
    key = uuid5(NAMESPACE_URL, "mam-natural-dev:0")
    for extractor in (extract, extract_combined):
        result = run([line], extractor).resolution
        assert result.status == "insufficient" and not result.evidence_ids
    diagnostic = run([
        f"Vigente desde {DATE}: {old}",
        f"Sustituye {key} desde 2026-01-02T09:00Z: {new}",
    ]).resolution
    assert diagnostic.value == new and diagnostic.status == "last_visible_unverified"


@pytest.mark.parametrize("a,b", CLASHES)
def test_raw_clash_is_missed_but_structured_control_sees_conflict(a, b):
    for extractor in (extract, extract_combined):
        result = run([a, b], extractor).resolution
        assert result.status == "insufficient" and not result.evidence_ids
    diagnostic = run([f"Vigente desde {DATE}: opción-a", f"Vigente desde {DATE}: opción-b"]).resolution
    assert diagnostic.status == "visible_conflict"
    assert len(diagnostic.evidence_ids) == 2


@pytest.mark.parametrize("text,qualifier", NEGATIVES)
def test_negative_is_not_promoted(text, qualifier):
    for extractor in (extract, extract_combined):
        result = run([text], extractor, qualifier=qualifier).resolution
        assert result.status == "insufficient" and not result.evidence_ids


def test_existing_explicit_spanish_grammar_is_alive():
    result = run(["Desde el 2 de enero de 2026 a las 08:00 UTC, queda confirmada la opción «papel»."],
                 extract_combined).resolution
    assert result.status == "last_visible_unverified" and result.value == "papel"
