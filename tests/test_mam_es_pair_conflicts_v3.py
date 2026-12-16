from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from zoneinfo import ZoneInfo

import pytest

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_es_pair_conflicts import Context, Receipt, detect_pair
from tests.test_mam_dev2_natural_contradictions_v3 import CLASHES

SCOPE = ("fixture", "project", "scope")
BEGIN = datetime.fromisoformat("2026-02-05T00:00+00:00")
END = datetime.fromisoformat("2026-02-06T00:00+00:00")
MID = datetime.fromisoformat("2026-02-05T12:00+00:00")
CTX = Context(SCOPE, "event-20260205", "hour", BEGIN, END, True, True)
EXAMPLES = list(zip(("location", "door", "hour", "medium"), CLASHES, strict=True))[:3] + [
    ("hour", ("Empezamos a las ocho de la mañana.", "Empezamos a las nueve de la mañana.")),
    ("medium", ("La última versión se entrega en papel.", "La última versión se entrega en digital.")),
    ("location", ("El turno empieza en la sala norte.", "El turno arranca en la sala sur.")),
]


@pytest.fixture
def store():
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        yield db
    finally:
        db.close()


def add(store, rows, *, second_at=datetime(2026, 2, 4), second_metadata=None):
    for index, (rid, text) in enumerate(zip(("a", "b"), rows, strict=True)):
        store.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, content=text,
                               importance=0.5, created_at=second_at if index else datetime(2026, 2, 4),
                               metadata=second_metadata if index and second_metadata else {}),
                  alone=True)


def receipts(rows, *, second_at=BEGIN):
    return {rid: Receipt(SCOPE, rid, sha256(raw.encode("utf-8")).hexdigest(), arrived)
            for rid, raw, arrived in zip(("a", "b"), rows, (BEGIN, second_at), strict=True)}


def run(store, ctx=CTX, other=None, ids=("a", "b"), *, proof=None):
    if proof is None:
        proof = receipts(tuple(store.get(rid).content if store.get(rid) else "" for rid in ("a", "b")))
    return detect_pair(store, SCOPE, ids, {"a": ctx, "b": other or ctx},
                       as_of=MID, known_at=MID, receipts=proof)


@pytest.mark.parametrize("field,rows", EXAMPLES)
def test_returns_two_original_spans_without_choosing(field, rows, store):
    add(store, rows)
    ctx = replace(CTX, field=field)
    result = run(store, ctx)
    assert result is not None
    assert set(vars(result)) == {"citations"}
    assert tuple(c.memory_id for c in result.citations) == ("a", "b")
    for raw, citation in zip(rows, result.citations, strict=True):
        assert raw[citation.value.start:citation.value.end] == citation.value.text
    assert run(store, ctx, ids=("b", "a")).citations == result.citations[::-1]


@pytest.mark.parametrize("other", [
    replace(CTX, scope=("fixture", "another-project", "scope")),
    replace(CTX, slot="different-event"),
    replace(CTX, slot=""),
    replace(CTX, end=MID),
    replace(CTX, start=BEGIN.replace(tzinfo=None)),
    replace(CTX, authority_verified=False),
    replace(CTX, authorized=False),
    replace(CTX, proposal=True),
    replace(CTX, field="door"),
])
def test_trust_or_context_mismatch_is_not_a_conflict(store, other):
    add(store, CLASHES[2])
    assert run(store, other=other) is None


@pytest.mark.parametrize("rows", [
    ("El turno empieza en el almacén.", "El turno arranca en almacén."),
    ("El jueves solo se abre la de abajo.", "El viernes solo se abre la de arriba."),
    ("Empezamos a las ocho de la mañana.", "Empezamos a las nueve de la noche."),
    ("Empezamos a las ocho.", "¿Empezamos a las nueve?"),
    ("Empezamos a las ocho.", "No empezamos a las nueve."),
    ("Empezamos a las ocho.", "Si nos confirman, empezamos a las nueve."),
    ("Empezamos a las ocho.", "Dicen que empezamos a las nueve."),
    ("Empezamos a las ocho.", "Empezamos a las nueve o a las diez."),
])
def test_alias_and_language_boundaries(store, rows):
    add(store, rows)
    for field in ("hour", "location", "door"):
        assert run(store, replace(CTX, field=field)) is None


def test_future_arrival_is_not_used(store):
    add(store, CLASHES[2])
    assert run(store, proof=receipts(CLASHES[2], second_at=END)) is None


def test_purged_original_is_not_used(store):
    add(store, CLASHES[2])
    assert run(store) is not None
    assert store.purge(["b"]) == 1
    assert run(store) is None


def test_a_record_marked_proposal_is_not_promoted(store):
    add(store, CLASHES[2], second_metadata={"kind": "proposal"})
    assert run(store) is None


def test_same_original_is_not_counted_twice(store):
    add(store, CLASHES[2])
    assert run(store, ids=("a", "a")) is None


def test_changed_original_during_read_is_not_cited(store, monkeypatch):
    add(store, CLASHES[2])
    get = store.get
    proof = receipts(CLASHES[2])
    count = 0
    def changed(rid):
        nonlocal count
        count += 1
        row = get(rid)
        return row if count <= 2 else replace(row, content="Otra versión.")
    monkeypatch.setattr(store, "get", changed)
    assert run(store, proof=proof) is None


@pytest.mark.parametrize(("offset", "as_of", "conflict"), [
    (6, BEGIN + timedelta(hours=5), False),
    (6, BEGIN + timedelta(hours=6), True),
    (6, MID, True),
    (6, END, False),
    (24, END - timedelta(seconds=1), False),
    (24, END, False),
    (24, END + timedelta(hours=1), False),
])
def test_same_event_uses_effective_overlap_not_identical_windows(store, offset, as_of, conflict):
    add(store, CLASHES[2])
    second = replace(CTX, start=BEGIN + timedelta(hours=offset), end=END + timedelta(days=1))
    result = detect_pair(store, SCOPE, ("a", "b"), {"a": CTX, "b": second},
                         as_of=as_of, known_at=MID, receipts=receipts(CLASHES[2]))
    assert (result is not None) == conflict
    if result:
        assert tuple(c.memory_id for c in result.citations) == ("a", "b")


@pytest.mark.parametrize("as_of_fold, conflict", [(0, True), (1, False)])
def test_repeated_local_hour_uses_real_overlap(store, as_of_fold, conflict):
    add(store, CLASHES[2])
    madrid = ZoneInfo("Europe/Madrid")
    # 02:40 on the first occurrence is earlier than 02:30 on the second.
    cutoff = datetime(2026, 10, 25, 2, 30, tzinfo=madrid, fold=1)
    as_of = datetime(2026, 10, 25, 2, 40, tzinfo=madrid, fold=as_of_fold)
    first = replace(CTX, start=datetime(2026, 10, 25, 0, 0, tzinfo=timezone.utc), end=cutoff)
    second = replace(first, start=datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc),
                     end=datetime(2026, 10, 25, 3, 0, tzinfo=timezone.utc))
    result = detect_pair(store, SCOPE, ("a", "b"), {"a": first, "b": second},
                         as_of=as_of, known_at=MID, receipts=receipts(CLASHES[2]))
    assert (result is not None) == conflict


def test_backdated_source_only_counts_after_verified_receipt(store):
    add(store, CLASHES[2], second_at=datetime(2026, 2, 3))
    arrived = MID + timedelta(hours=1)
    proof = receipts(CLASHES[2], second_at=arrived)
    contexts = {"a": CTX, "b": CTX}

    def replay(known_at, records):
        return detect_pair(store, SCOPE, ("a", "b"), contexts, as_of=MID,
                           known_at=known_at, receipts=records)

    assert replay(arrived - timedelta(seconds=1), proof) is None
    assert replay(arrived, proof) is not None
    assert replay(arrived + timedelta(hours=1), proof) is not None
    assert replay(arrived + timedelta(hours=1), {"a": proof["a"]}) is None


@pytest.mark.parametrize("changes", [
    {"scope": ("fixture", "another-project", "scope")},
    {"memory_id": "different-memory"},
    {"content_sha256": "0" * 64},
    {"received_at": BEGIN.replace(tzinfo=None)},
])
def test_receipt_must_bind_the_original_revision(store, changes):
    add(store, CLASHES[2], second_metadata={"received_at": BEGIN.isoformat()})
    proof = receipts(CLASHES[2])
    proof["b"] = replace(proof["b"], **changes)
    assert run(store, proof=proof) is None


@pytest.mark.parametrize(("field", "positive", "negative"), [
    ("hour", "Empezamos a las ocho.", "No empezamos a las ocho."),
    ("hour", "Empezamos a las ocho de la mañana.", "No empezamos a las ocho de la mañana."),
    ("location", "El turno arranca en el almacén.", "El turno no empieza en almacén."),
    ("medium", "La entrega es digital.", "La entrega no es digital."),
])
def test_direct_denial_of_the_same_value_carries_both_originals(store, field, positive, negative):
    add(store, (positive, negative))
    ctx = replace(CTX, field=field)
    result = run(store, ctx)
    assert result is not None
    assert tuple(c.memory_id for c in result.citations) == ("a", "b")
    assert tuple(c.asserted for c in result.citations) == (True, False)
    assert tuple(c.statement.text for c in result.citations) == (positive, negative)
    assert run(store, ctx, ids=("b", "a")).citations == result.citations[::-1]


@pytest.mark.parametrize(("field", "rows"), [
    ("hour", ("No empezamos a las ocho.", "No empezamos a las nueve.")),
    ("hour", ("Empezamos a las ocho de la mañana.", "No empezamos a las ocho de la noche.")),
    ("hour", ("La hora confirmada es a las ocho.", "No empezamos a las ocho.")),
    ("hour", ("Empezamos a las ocho.", "No está confirmado que empecemos a las ocho.")),
    ("hour", ("Empezamos a las ocho.", "¿No empezamos a las ocho?")),
    ("hour", ("Empezamos a las ocho.", "Si nos avisan, no empezamos a las ocho.")),
    ("hour", ("Empezamos a las ocho.", "No empezamos a las ocho o a las nueve.")),
    ("medium", ("La entrega es digital.", "La entrega no es necesariamente digital.")),
    ("location", ("El turno empieza en la sala norte.", "El turno no acaba en la sala norte.")),
])
def test_denial_applies_to_the_same_explicit_predicate_only(store, field, rows):
    add(store, rows)
    assert run(store, replace(CTX, field=field)) is None


@pytest.mark.parametrize(("field", "rows"), [
    ("hour", ("Empezamos a las ocho de la mañana.", "La hora confirmada es a las nueve de la mañana.")),
    ("medium", CLASHES[3]),
])
def test_two_assertions_with_different_predicates_are_not_proven_conflicts(store, field, rows):
    # The start can differ from the schedule, and the final version can use
    # a different medium than the delivery as a whole. Same slot isn't enough.
    add(store, rows)
    ctx = replace(CTX, field=field)
    assert run(store, ctx) is None
    assert run(store, ctx, ids=("b", "a")) is None
