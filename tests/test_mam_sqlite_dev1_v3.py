"""DEV1a contracts against real isolated SQLite ranking; not a benchmark."""
from dataclasses import replace
from datetime import datetime
from uuid import UUID

import pytest

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord, MemoryStatus
from observatory.mam_sqlite_dev1 import Grant, extract, retrieve


SCOPE = ("account-a", "museum", "entrance")
OTHER = ("account-a", "museum", "staff")
EARLY = "2026-04-02T08:00Z"
LATE = "2026-04-02T10:00Z"
END = datetime.fromisoformat("2026-04-02T18:00+00:00")
CREATED = datetime(2026, 4, 2, 8)
A, B, C = (str(UUID(int=n)) for n in (1, 2, 3))
ANCHOR = f"Vigente desde {EARLY}: norte"
REVISION = f"Sustituye {A} desde {LATE}: sur"
REVOKE = f"Revoca {A} desde {LATE}"
TRUST = Grant(SCOPE, True, True)


def record(key, content, **metadata):
    return MemoryRecord(content=content, kind=MemoryKind.EPISODIC,
                        importance=0.5, created_at=CREATED, id=key,
                        metadata=metadata)


@pytest.fixture
def store():
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        yield db
    finally:
        db.close()


def add(store, *records):
    for item in records:
        store.add(item, alone=True)


def run(store, grants, query=ANCHOR, directed=False, as_of=END):
    return retrieve(store, query, SCOPE, grants, as_of=as_of, known_at=END,
                    directed=directed)


def stats(store):
    return [(r.id, r.access_count, r.last_accessed_at, r.updated_at)
            for r in store.all(include_inactive=True)]


def test_strict_grammar_and_external_authority():
    original = record(A, ANCHOR)
    c = extract(original, TRUST, SCOPE)
    assert c.claim.action == "assert"
    assert c.claim.value == "norte"
    assert c.claim.received.isoformat() == "2026-04-02T08:00:00+00:00"
    assert c.claim.effective.isoformat() == "2026-04-02T08:00:00+00:00"
    assert c.original.text[c.claim.start:c.claim.end] == c.claim.excerpt
    transition = extract(record(B, REVISION), TRUST, SCOPE)
    assert transition.claim.target == A and transition.claim.action == "replace"
    for text in (ANCHOR + " pero no", ANCHOR.replace("Z", ""),
                 ANCHOR.replace("04-02", "04-99"), REVISION.replace(A, "fake"),
                 "La puerta cambia mañana"):
        assert extract(record(A, text), TRUST, SCOPE) is None
    for grant in (replace(TRUST, authorized=False), replace(TRUST, authority_verified=False),
                  replace(TRUST, proposal=True), replace(TRUST, scope=OTHER)):
        assert extract(original, grant, SCOPE) is None
    assert extract(record(A, ANCHOR, kind="proposal"), TRUST, SCOPE) is None
    assert extract(replace(original, status=MemoryStatus.FORGOTTEN), TRUST, SCOPE) is None


def test_real_rank_and_directed_revision_without_mutating_access(store):
    # Duplicate textual distractor belongs to another event; alone=True keeps it separate.
    add(store, record(A, ANCHOR), record(C, ANCHOR), record(B, REVISION))
    grants = {A: TRUST, B: TRUST, C: replace(TRUST, scope=OTHER)}
    before = stats(store)
    assert {r.id for r in store.search(ANCHOR, top_k=2, record_access=False)} == {A, C}
    baseline = run(store, grants)
    candidate = run(store, grants, directed=True)
    assert baseline.selected_ids == (A,)
    assert baseline.resolution.status == "last_visible_unverified"
    assert baseline.resolution.value == "norte"
    assert candidate.selected_ids == (A, B)
    assert candidate.directed_calls == 1 and baseline.directed_calls == 0
    assert candidate.resolution.status == "last_visible_unverified"
    assert candidate.resolution.value == "sur"
    assert stats(store) == before


@pytest.mark.parametrize("grant", [Grant(OTHER, True, True), Grant(SCOPE, False, True),
                                    Grant(SCOPE, True, False), Grant(SCOPE, True, True, True)])
def test_wrong_scope_or_untrusted_revision_cannot_be_promoted(store, grant):
    add(store, record(A, ANCHOR), record(C, ANCHOR), record(B, REVISION))
    candidate = run(store, {A: TRUST, C: Grant(OTHER, True, True), B: grant}, directed=True)
    assert candidate.selected_ids == (A,)
    assert candidate.resolution.value == "norte"
    assert candidate.resolution.status == "last_visible_unverified"


def test_competing_evidence_never_displaced(store):
    add(store, record(A, ANCHOR), record(C, f"Vigente desde {EARLY}: este"),
        record(B, REVISION))
    query = f"Vigente desde {EARLY}"
    assert {r.id for r in store.search(query, top_k=2, record_access=False)} == {A, C}
    baseline = run(store, {A: TRUST, B: TRUST, C: TRUST}, query)
    candidate = run(store, {A: TRUST, B: TRUST, C: TRUST}, query, directed=True)
    assert candidate == baseline
    assert candidate.resolution.status == "visible_conflict"
    assert set(candidate.resolution.evidence_ids) == {A, C}


def test_reverse_lookup_and_purge(store):
    add(store, record(B, REVISION), record(C, REVISION), record(A, ANCHOR))
    grants = {A: TRUST, B: TRUST, C: Grant(OTHER, True, True)}
    baseline = run(store, grants, REVISION)
    candidate = run(store, grants, REVISION, directed=True)
    assert baseline.selected_ids == (B,)
    assert baseline.resolution.status == "insufficient"
    assert candidate.selected_ids == (B, A)
    assert candidate.resolution.value == "sur"
    assert store.purge([A]) == 1
    after = run(store, grants, REVISION, directed=True)
    assert A not in after.selected_ids and A not in after.resolution.evidence_ids
    assert after.resolution.status == "insufficient"


def test_revocation_is_not_certified_by_top_two(store):
    add(store, record(A, ANCHOR), record(C, ANCHOR), record(B, REVOKE))
    result = run(store, {A: TRUST, B: TRUST, C: Grant(OTHER, True, True)}, directed=True)
    assert result.selected_ids == (A, B)
    assert result.resolution.status == "insufficient"
    assert result.resolution.value is None


def test_fresh_reread_rejects_changed_or_inactive_original(store, monkeypatch):
    add(store, record(A, ANCHOR))
    get = store.get
    count = 0

    def changing(key):
        nonlocal count
        item = get(key)
        count += 1
        # search itself calls get, then candidate read, then final re-read
        if key == A and count >= 3:
            return replace(item, status=MemoryStatus.FORGOTTEN)
        return item

    monkeypatch.setattr(store, "get", changing)
    result = run(store, {A: TRUST})
    assert result.selected_ids == ()
    assert result.resolution.status == "insufficient"
