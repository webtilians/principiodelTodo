"""Complete bounded scans and exact active-memory retrieval."""
import json

import pytest

from src.infinito3.mcp_server import AgentMemory
from src.infinito3.types import MemoryKind, MemoryRecord


@pytest.fixture
def memory(tmp_path):
    agent = AgentMemory(str(tmp_path / "memory.db"))
    yield agent
    agent.close()


def add(memory, content, project="INFINITO", kind="fact", day="2026-12-01"):
    return memory.store.add(MemoryRecord(
        content=content, kind=MemoryKind.SEMANTIC, importance=.6,
        metadata={"project": project, "kind": kind, "said_at": day}), alone=True)


def scan(memory, **filters):
    cursor = None
    ids = []
    total = None
    snapshot = None
    while True:
        response = memory.list_memories_page(cursor=cursor, **filters)
        assert len(response) <= filters.get("max_chars", 16_000)
        page = json.loads(response)
        assert page["status"] == "ok" and not page["truncated"]
        assert page["offset"] == len(ids)
        if total is None:
            total, snapshot = page["total"], page["snapshot"]
        assert total == page["total"] and snapshot == page["snapshot"]
        assert page["returned"] == len(page["records"])
        ids.extend(record["id"] for record in page["records"])
        cursor = page["next_cursor"]
        assert page["has_more"] == (cursor is not None)
        if cursor is None:
            assert len(ids) == total
            assert len(set(ids)) == total
            return ids


def test_scan_more_than_200_preserves_legacy_api(memory):
    expected = [add(memory, f"Original event number {i}") for i in range(231)]
    expected.append(add(memory, "An imported older event", day="2026-11-01"))
    actual = scan(memory, project="INFINITO", page_size=17, max_chars=5000)
    assert actual == [r.id for r in sorted(expected, key=lambda r: (r.metadata["said_at"], r.id))]
    assert "the 200 most recent of 232" in memory.list_memories("INFINITO")


def test_literal_dossier_filter_and_exact_project(memory):
    a = add(memory, "DOSSIER MAM-v1 part 1", kind="proposal")
    b = add(memory, "dossier mam-V1 part 2", kind="proposal")
    c = add(memory, "INFINITO DOSSIER MAM-v1 part 3", project="", kind="proposal")
    add(memory, "DOSSIER MAM-v1 unrelated project", project="OTHER", kind="proposal")
    add(memory, "DOSSIER MAM-v1 wrong category")
    assert set(scan(memory, project="infinito", kind="proposal", contains="DOSSIER MAM-v1")) == {a.id, b.id}
    assert set(scan(memory, project="INFINITO", kind="proposal", contains="dossier mam-v1",
                    include_untagged_matches=True)) == {a.id, b.id, c.id}
    assert scan(memory, project="") == [c.id]
    missing = json.loads(memory.list_memories_page(project="INFINITO", contains="no such phrase"))
    assert missing["total"] == 0 and missing["next_cursor"] is None


def test_cursor_rejects_changed_scope_or_content(memory):
    for i in range(4):
        add(memory, f"Event {i}")
    first = json.loads(memory.list_memories_page(project="INFINITO", page_size=2))
    cursor = first["next_cursor"]
    assert json.loads(memory.list_memories_page(project="other", cursor=cursor))["reason"] == "snapshot_changed"
    add(memory, "Late imported event", day="2025-01-01")
    changed = json.loads(memory.list_memories_page(project="INFINITO", cursor=cursor))
    assert changed["reason"] == "snapshot_changed" and changed["restart_required"]
    assert changed["records"] == [] and changed["next_cursor"] is None
    assert len(scan(memory, project="INFINITO", page_size=2)) == 5
    assert json.loads(memory.list_memories_page(cursor="bad"))["reason"] == "invalid_cursor"


def test_character_budget_never_cuts_or_advances_past_oversize_record(memory):
    record = add(memory, "x" * 1700)
    small = json.loads(memory.list_memories_page(max_chars=1000))
    assert small["reason"] == "record_exceeds_budget"
    assert small["memory_id"] == record.id and small["returned"] == 0 and small["required_chars"] > 1000
    response = memory.list_memories_page(max_chars=small["required_chars"])
    assert len(response) <= small["required_chars"]
    page = json.loads(response)
    assert page["records"][0]["content"] == record.content and not page["truncated"]
    for size in (0, 101, True):
        assert json.loads(memory.list_memories_page(page_size=size))["reason"] == "invalid_page_size"
    for size in (999, 100001):
        assert json.loads(memory.list_memories_page(max_chars=size))["reason"] == "invalid_max_chars"


def test_exact_lookup_never_ranks_or_returns_forgotten_and_superseded(memory):
    record = add(memory, "Exact source, including\nnewlines and \"quotes\".")
    class NoRank:
        def rank(self, *args):
            raise AssertionError("Exact lookup must not rank")
    memory.ranker = NoRank()
    exact = json.loads(memory.get_memory(record.id))
    assert exact["found"] and exact["memory"]["content"] == record.content
    assert not json.loads(memory.get_memory(record.id[:8]))["found"]
    assert not json.loads(memory.get_memory("unknown"))["found"]
    assert memory.forget([record.id]).startswith("Deleted 1")
    assert not json.loads(memory.get_memory(record.id))["found"]
    old = memory.remember("Me llamo Ana.").split()[2].rstrip(".")
    assert "replaces an earlier value" in memory.remember("Me llamo Lucía.")
    assert not json.loads(memory.get_memory(old))["found"]


def test_forgetting_between_pages_invalidates_snapshot(memory):
    a = add(memory, "Event A")
    add(memory, "Event B")
    first = json.loads(memory.list_memories_page(page_size=1))
    memory.forget([a.id])
    second = json.loads(memory.list_memories_page(cursor=first["next_cursor"]))
    assert second["reason"] == "snapshot_changed"
    assert a.id not in scan(memory)


def test_recall_reports_selected_scope_without_claiming_exhaustive(memory):
    for i in range(5):
        add(memory, f"Similar project event {i}")
    recalled = memory.recall("project event", limit=2)
    assert "Selected 2 of 5 active memories in scope" in recalled
    assert "Selection is not exhaustive" in recalled
    assert "Selected 5 of 5 active memories in scope" in memory.recall("project event")
