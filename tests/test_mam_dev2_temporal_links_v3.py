"""Constructed R-only DEV controls, not the independent comparison set."""
from datetime import datetime

import pytest

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_sqlite_dev1 import Grant, retrieve

SCOPE = ("fixture", "observatory", "alarm-door")
OTHER = ("fixture", "observatory", "staff-door")
A = "1b51d117-8001-4a56-a51a-9341db77ee11"
D = "3a7d61ab-64b1-42eb-aae5-c42f0943c702"
EARLY = "2026-08-03T08:00:00+00:00"
END = datetime.fromisoformat("2026-08-03T14:00:00+00:00")
GOOD = "c246d95e-c655-40c1-bc8f-0c479c126a31"
BAD = "da51e2d6-afb7-477b-bec7-db428ee70452"
ANCHOR = "Vigente desde 2026-08-03T08:00+00:00: alameda"


def put(db, key, content, importance=0.5, received=EARLY, **metadata):
    return db.add(MemoryRecord(id=key, content=content, kind=MemoryKind.EPISODIC,
                               created_at=datetime.fromisoformat(received).replace(tzinfo=None), importance=importance,
                               metadata=metadata), alone=True)


def replacement(clock, value):
    return f"Sustituye {A} desde {clock}: {value}"


@pytest.fixture
def scenario():
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    put(db, A, ANCHOR)
    put(db, D, ANCHOR)
    put(db, GOOD, replacement("2026-08-03T11:00+00:00", "iris"), importance=0.15)
    grants = {A: Grant(SCOPE, True, True), GOOD: Grant(SCOPE, True, True), D: Grant(OTHER, True, True)}
    try:
        yield db, grants
    finally:
        db.close()


def run(scenario, directed=False, guarded=False):
    db, grants = scenario
    return retrieve(db, ANCHOR, SCOPE, grants, as_of=END, known_at=END,
                    directed=directed, guarded_successors=guarded)


@pytest.mark.parametrize(("effect", "receipt"), [
    ("2026-08-03T16:00+00:00", EARLY),
    ("2026-08-03T11:00+00:00", "2026-08-03T16:00:00+00:00"),
])
def test_future_or_late_reverse_link_does_not_consume_the_slot(scenario, effect, receipt):
    db, grants = scenario
    put(db, BAD, replacement(effect, "laurel"), importance=0.99, received=receipt)
    grants[BAD] = Grant(SCOPE, True, True)
    before = [(x.id, x.access_count, x.last_accessed_at) for x in db.all()]
    plain = run(scenario)
    original = run(scenario, directed=True)
    guarded = run(scenario, directed=True, guarded=True)
    assert plain.resolution.value == "alameda"
    assert original.selected_ids == (A, BAD)
    assert original.resolution.value == "alameda"
    assert guarded.selected_ids == (A, GOOD)
    assert guarded.resolution.value == "iris"
    assert guarded.resolution.status == "last_visible_unverified"
    assert original.directed_calls == guarded.directed_calls == 1
    assert [(x.id, x.access_count, x.last_accessed_at) for x in db.all()] == before


def test_competing_successors_are_not_silently_resolved(scenario):
    db, grants = scenario
    put(db, BAD, replacement("2026-08-03T11:00+00:00", "laurel"), importance=0.99)
    grants[BAD] = Grant(SCOPE, True, True)
    assert run(scenario, directed=True).resolution.value == "laurel"
    guarded = run(scenario, directed=True, guarded=True)
    assert guarded.resolution.status == "insufficient"
    assert guarded.resolution.value is None and not guarded.resolution.evidence_ids
    assert guarded.directed_calls == 1


@pytest.mark.parametrize("reason", ["scope", "proposal", "authority", "purged"])
def test_guarded_links_still_respect_source_limits(scenario, reason):
    db, grants = scenario
    put(db, BAD, replacement("2026-08-03T11:00+00:00", "laurel"), importance=0.99)
    grants[BAD] = Grant(OTHER if reason == "scope" else SCOPE, True,
                        reason != "authority", proposal=reason == "proposal")
    if reason == "purged":
        assert db.purge([BAD]) == 1
    guarded = run(scenario, directed=True, guarded=True)
    assert guarded.selected_ids == (A, GOOD)
    assert guarded.resolution.value == "iris"
    assert guarded.resolution.status == "last_visible_unverified"
    assert guarded.directed_calls == 1


def test_guarded_path_rejects_offsetless_cutoff(scenario):
    db, grants = scenario
    with pytest.raises(ValueError, match="timezone aware"):
        retrieve(db, ANCHOR, SCOPE, grants, as_of=END.replace(tzinfo=None), known_at=END,
                 directed=True, guarded_successors=True)


@pytest.mark.parametrize("reason", ["scope", "proposal", "authority"])
def test_wider_equal_initial_pool_can_supply_a_usable_anchor(scenario, reason):
    db, grants = scenario
    lead = "b9c9b614-3cfa-4606-923b-252ae2eb4493"
    distractor = "79dff2d9-2506-4316-9b26-7005a7a3a53b"
    put(db, lead, ANCHOR, importance=0.99)
    put(db, distractor, ANCHOR, importance=0.98)
    grants[lead] = grants[distractor] = Grant(
        OTHER if reason == "scope" else SCOPE, True, reason != "authority",
        proposal=reason == "proposal",
    )
    # Remove the original fixture's auxiliary distractor to freeze the rank.
    assert db.purge([D]) == 1
    assert [row.id for row in db.search(ANCHOR, top_k=3, record_access=False)] == [lead, distractor, A]
    before = [(x.id, x.access_count, x.last_accessed_at) for x in db.all()]
    def arm(limit, directed):
        return retrieve(db, ANCHOR, SCOPE, grants, as_of=END, known_at=END,
                        directed=directed, guarded_successors=True, candidate_limit=limit)
    for directed in (False, True):
        narrow = arm(2, directed)
        assert not narrow.selected_ids and narrow.directed_calls == 0
    plain, linked = arm(3, False), arm(3, True)
    assert plain.selected_ids == (A,) and plain.resolution.value == "alameda"
    assert linked.selected_ids == (A, GOOD) and linked.resolution.value == "iris"
    assert linked.resolution.status == "last_visible_unverified"
    assert linked.directed_calls == 1
    assert [(x.id, x.access_count, x.last_accessed_at) for x in db.all()] == before


@pytest.mark.parametrize("crowded", [False, True])
def test_matched_secondary_search_text_or_explicit_original_id(scenario, crowded, monkeypatch):
    db, grants = scenario
    if crowded:
        for i in range(5):
            item = f"same-words-{i}"
            put(db, item, ANCHOR, importance=0.4 - i / 100)
            grants[item] = Grant(OTHER, True, True)
    calls = []
    actual = db.search
    def audit(query, *, top_k, record_access):
        calls.append((query, top_k, record_access))
        return actual(query, top_k=top_k, record_access=record_access)
    monkeypatch.setattr(db, "search", audit)
    def arm(text):
        calls.clear()
        result = retrieve(db, ANCHOR, SCOPE, grants, as_of=END, known_at=END,
                          directed=True, guarded_successors=True, reverse_query_by_text=text)
        assert calls == [(ANCHOR, 2, False), (ANCHOR if text else A, 5, False)]
        assert result.directed_calls == 1
        assert result.resolution.status == "last_visible_unverified"
        return result
    by_id, by_text = arm(False), arm(True)
    assert by_id.selected_ids == (A, GOOD) and by_id.resolution.value == "iris"
    if crowded:
        assert by_text.selected_ids == (A,) and by_text.resolution.value == "alameda"
    else:
        assert by_text == by_id


@pytest.mark.parametrize("reason", ["same_value", "future", "out_of_scope", "purged"])
def test_full_pair_check_does_not_invent_a_rival(scenario, reason):
    db, grants = scenario
    assert db.purge([D]) == 1
    put(db, BAD, replacement("2026-08-03T20:00+00:00" if reason == "future"
                             else "2026-08-03T11:00+00:00",
                             "iris" if reason == "same_value" else "laurel"), importance=0.01)
    grants[BAD] = Grant(OTHER if reason == "out_of_scope" else SCOPE, True, True)
    if reason == "purged":
        assert db.purge([BAD]) == 1
    result = retrieve(db, ANCHOR, SCOPE, grants, as_of=END, known_at=END,
                      directed=True, guarded_successors=True, check_siblings_when_full=True)
    assert result.selected_ids == (A, GOOD)
    assert result.resolution.value == "iris"
    assert result.resolution.status == "last_visible_unverified"
    assert result.directed_calls == 1
