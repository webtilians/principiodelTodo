from datetime import datetime

import pytest

from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord
from observatory.ams_shadow_source_replay import Grant, compare


SCOPE = "fixture-es"
QUERY = "Arco sur revisión de acceso"
CHORUS = "Arco sur revisión de acceso esta tarde."
NEEDED = "Arco sur revisión de acceso con permiso ámbar."
VERIFIED = ("field-log", "entry-6", "revision-a")


@pytest.fixture
def store():
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        yield db
    finally:
        db.close()


def add(db, key, text, importance=0.5):
    return db.add(MemoryRecord(id=key, content=text, kind=MemoryKind.EPISODIC,
                               importance=importance, created_at=datetime(2026, 8, 3)),
                  alone=True)


def fixture(db, second=Grant(SCOPE, verified_origin=VERIFIED), second_text=CHORUS):
    add(db, "a", CHORUS, 0.99)
    add(db, "b", second_text, 0.98)
    add(db, "c", NEEDED, 0.01)
    return {"a": Grant(SCOPE, verified_origin=VERIFIED), "b": second, "c": Grant(SCOPE)}


def test_only_verified_replay_opens_slot_and_keeps_source_addressable(store):
    grants = fixture(store)
    before = [(x.id, x.access_count, x.last_accessed_at) for x in store.all()]
    results = compare(store, QUERY, SCOPE, grants)
    assert results["plain"] == ("a", "b")
    assert results["verified_replay"] == ("a", "c")
    assert store.get("b").content == CHORUS
    assert [(x.id, x.access_count, x.last_accessed_at) for x in store.all()] == before


@pytest.mark.parametrize("origin", [
    ("another-log", "entry-6", "revision-a"),
    ("field-log", "entry-6", "revision-b"),
    None,
    ("field-log", "entry-6", ""),
])
def test_text_alone_would_hide_distinct_or_unverified_origins(store, origin):
    grants = fixture(store, Grant(SCOPE, verified_origin=origin))
    results = compare(store, QUERY, SCOPE, grants)
    assert results["plain"] == results["verified_replay"] == ("a", "b")
    assert results["text_only"] == ("a", "c")


def test_same_event_with_changed_bytes_does_not_get_collapsed(store):
    grants = fixture(store, second_text="Arco sur revisión de acceso nunca por la tarde.")
    results = compare(store, QUERY, SCOPE, grants)
    assert set(results["verified_replay"]) == {"a", "b"}


@pytest.mark.parametrize("failure", ["wrong_scope", "unauthorized", "purged"])
def test_missing_or_unreadable_citation_never_spends_slot(store, failure):
    grants = fixture(store)
    if failure == "purged":
        assert store.purge(["b"]) == 1
    else:
        grants["b"] = Grant("different" if failure == "wrong_scope" else SCOPE,
                            authorized=failure != "unauthorized", verified_origin=VERIFIED)
    assert compare(store, QUERY, SCOPE, grants) == {
        arm: ("a", "c") for arm in ("plain", "text_only", "verified_replay")
    }


def test_real_utf8_budget_prevents_backfilling_when_detail_does_not_fit(store):
    grants = fixture(store)
    budget = len(CHORUS.encode("utf-8")) + len(NEEDED)  # one byte too few (á)
    assert compare(store, QUERY, SCOPE, grants, byte_budget=budget)["verified_replay"] == ("a",)


def replay_pool(db, *, denied=False):
    grants = {}
    for i in range(8):
        rid = f"copy-{i}"
        add(db, rid, CHORUS, importance=0.99 - i / 100)
        grants[rid] = Grant(SCOPE, verified_origin=VERIFIED)
    if denied:
        add(db, "private", NEEDED, importance=0.94)
        grants["private"] = Grant(SCOPE, authorized=False)
    add(db, "rare", NEEDED, importance=0.01)
    grants["rare"] = Grant(SCOPE)
    return grants


def test_identify_fetched_emitted_and_reopenable_after_eight_replays(store):
    grants = replay_pool(store)
    ranked = [row.id for row in store.search(QUERY, top_k=9, record_access=False)]
    assert ranked == [f"copy-{i}" for i in range(8)] + ["rare"]
    at_eight = compare(store, QUERY, SCOPE, grants, candidate_limit=8)
    at_nine = compare(store, QUERY, SCOPE, grants, candidate_limit=9)
    assert at_eight["plain"] == at_nine["plain"] == ("copy-0", "copy-1")
    assert at_eight["verified_replay"] == ("copy-0",)
    assert at_nine["verified_replay"] == ("copy-0", "rare")
    assert store.get("rare").content == NEEDED
    assert store.get("copy-7").content == CHORUS


def test_widening_does_not_promote_unauthorized_ninth(store):
    grants = replay_pool(store, denied=True)
    ranked = [row.id for row in store.search(QUERY, top_k=10, record_access=False)]
    assert ranked[-2:] == ["private", "rare"]
    at_nine = compare(store, QUERY, SCOPE, grants, candidate_limit=9)
    at_ten = compare(store, QUERY, SCOPE, grants, candidate_limit=10)
    assert at_nine["verified_replay"] == ("copy-0",)
    assert at_ten["verified_replay"] == ("copy-0", "rare")
    assert all("private" not in arm for arm in (*at_nine.values(), *at_ten.values()))


def test_candidate_budget_cannot_be_unbounded(store):
    with pytest.raises(ValueError, match="candidate limit"):
        compare(store, QUERY, SCOPE, {}, candidate_limit=17)
