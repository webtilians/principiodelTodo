"""DEV only: exercise trusted per-row metadata through real memory helpers."""

import json
from uuid import uuid4

import pytest

from src.infinito3 import mcp_server, memory_access


PROJECT = "Dev Faro"
A = "El worker propuso exportar a CSV."
B = "La persona corrigió la decisión a JSON."
FREE_SOURCE = "fixture:pointer"
KEY = "dev_bound_evidence"


@pytest.fixture
def memory(tmp_path):
    instance = mcp_server.AgentMemory(str(tmp_path / "memory.db"))
    try:
        yield instance
    finally:
        instance.close()


def add(memory, text, date="2026-03-03"):
    result = memory.remember(text, project=PROJECT, kind="fact", author="Fixture Worker",
                             source=FREE_SOURCE, date=date)
    assert result.startswith("Remembered as ")
    return result.split()[2].rstrip(".")


def attach(memory, memory_id):
    """Fixture-only trusted metadata write, not a tool parameter."""
    row = memory.store.get(memory_id)
    row.metadata[KEY] = {"memory_id": memory_id, "ref": uuid4().hex}
    store = memory.store
    with store._lock, store._conn:
        store._conn.execute(
            "UPDATE memories SET metadata_json=? WHERE id=?",
            (json.dumps(row.metadata), memory_id),
        )
    return row.metadata[KEY]["ref"]


def define_projection(monkeypatch):
    structural, line = memory_access._record, mcp_server._line

    def accepted(row):
        binding = row.metadata.get(KEY)
        return binding["ref"] if binding and binding["memory_id"] == row.id else None

    def with_record(row):
        result = structural(row)
        if ref := accepted(row):
            result["evidence_ref"] = ref
        return result

    def with_line(row, cut=None):
        output = line(row, cut)
        return output + f" (evidence_ref: {ref})" if (ref := accepted(row)) else output

    monkeypatch.setattr(memory_access, "_record", with_record)
    monkeypatch.setattr(mcp_server, "_line", with_line)


def page(memory, cursor=None):
    return json.loads(memory.list_memories_page(
        project=PROJECT, page_size=1, max_chars=1200, cursor=cursor,
    ))


def exact(memory, item_id):
    return json.loads(memory.get_memory(item_id))


def recall(memory):
    return memory.recall("worker propuso exportar a CSV decisión JSON",
                         project=PROJECT, limit=2)


def test_cursor_tracks_only_visible_fields_and_projection_is_consistent(memory, monkeypatch):
    item = add(memory, A)
    add(memory, "El proyecto incluye un manual.", "2026-03-04")
    initial = page(memory)
    assert initial["next_cursor"]
    with monkeypatch.context() as candidate_before:
        define_projection(candidate_before)
        before_evidence = page(memory)["next_cursor"]
    ref = attach(memory, item)
    assert page(memory)["snapshot"] == initial["snapshot"]  # stock view ignores the change
    assert ref not in recall(memory) and ref not in str(exact(memory, item))
    define_projection(monkeypatch)
    assert page(memory, before_evidence)["reason"] == "snapshot_changed"
    new = page(memory)
    assert new["records"][0]["evidence_ref"] == ref
    assert exact(memory, item)["memory"]["evidence_ref"] == ref
    assert recall(memory).count(ref) == 1
    assert page(memory, new["next_cursor"])["status"] == "ok"


def test_portal_correction_does_not_transfer_evidence(memory, monkeypatch):
    from src.infinito3 import remote_memory

    item = add(memory, A)
    add(memory, "El proyecto incluye un manual.", "2026-03-04")
    ref = attach(memory, item)
    define_projection(monkeypatch)
    cursor = page(memory)["next_cursor"]
    assert remote_memory._correct(memory, item, B) == "corrected"
    replacement = memory.replaced[item]
    assert replacement != item and not exact(memory, item)["found"]
    view = exact(memory, replacement)["memory"]
    assert (view["author"], view["source"]) == (remote_memory.BY_THE_USER, FREE_SOURCE)
    assert "evidence_ref" not in view and B in view["content"]
    assert ref not in recall(memory) and ref not in str(page(memory))
    assert page(memory, cursor)["reason"] == "snapshot_changed"


def test_actual_forget_removes_active_reference_and_serialized_bytes(memory, monkeypatch):
    item = add(memory, A)
    ref = attach(memory, item)
    define_projection(monkeypatch)
    assert ref.encode() in memory.store.to_bytes()
    assert memory.forget([item]).startswith("Deleted 1 ")
    assert not exact(memory, item)["found"]
    assert ref not in recall(memory) and page(memory)["records"] == []
    assert ref.encode() not in memory.store.to_bytes()


def test_encrypted_copy_follows_text_only_even_if_sync_temporarily_fails(memory, monkeypatch, tmp_path):
    pytest.importorskip("cryptography")
    from src.infinito3 import remote_memory, remote_shares

    class Accounts:
        folder = tmp_path

        def memory_folder(self, name):
            return tmp_path / "accounts" / name

        def exists(self, name):
            return name in {"ana", "bea"}

    accounts = Accounts()
    sender = remote_shares.Shelf(accounts, "ana", bytes(32))
    recipient = remote_shares.Shelf(accounts, "bea", bytes([1]) * 32)
    grant = {}

    def record_invite(key, data):
        grant.update(key=key, data=data, account="ana")
        return "fixture-token"

    sender.invite("Bea", "Ana", record_invite)
    recipient.accept(grant)
    box = sender.people()[0]["box"]
    item = add(memory, A)
    ref = attach(memory, item)
    define_projection(monkeypatch)
    text_a = exact(memory, item)["memory"]["content"]
    assert sender.share([box], item, text_a, "2026-03-03") == ["Bea"]

    def current_share():
        (copied,) = remote_shares.received(recipient.people(), "bea")
        assert ref not in repr(copied) and FREE_SOURCE not in repr(copied)
        return copied

    assert current_share()["text"] == text_a
    assert remote_memory._correct(memory, item, B) == "corrected"
    with monkeypatch.context() as failed_sync:
        def fail(_memory):
            raise OSError("synthetic write interruption")

        failed_sync.setattr(sender, "_follow", fail)
        sender.follow(memory)  # real follow handles the failure
    replacement = memory.replaced[item]
    assert current_share()["text"] == text_a  # share lag does not revive local proof
    assert not exact(memory, item)["found"]
    assert ref not in recall(memory)
    sender.follow(memory)
    assert B in current_share()["text"]
    assert current_share()["memory"] == replacement
    memory.forget([replacement])
    sender.follow(memory)
    assert remote_shares.received(recipient.people(), "bea") == []
