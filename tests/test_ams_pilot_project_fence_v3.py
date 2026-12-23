"""Frozen synthetic project-change acceptance slice for the AMS pilot."""
import pytest

from observatory.ams_note_event_shadow import admit_note
from observatory.ams_original_bindings import OriginalBindings, Scope
from tests.test_ams_device_ingest_boundary_v3 import _note
from tests.test_remote_devices_api_v3 import on_the_server, remote_device_api


def test_handler_receipt_does_not_confirm_changed_project(tmp_path):
    memory, _, _, submit = on_the_server(tmp_path)
    try:
        first, changed = _note(), _note("Proyecto Boreal")
        assert first["event_id"]  # Both submissions use exactly the same event key.
        changed["event_id"] = first["event_id"]
        code, result, _ = submit(first, client="c1")
        assert code == 200 and result["saved"]
        memory_id = result["memory_id"]
        assert submit(changed, client="c1") == (
            200, {"saved": True, "duplicate": True, "memory_id": memory_id}, 0
        )
        assert [(r.id, r.metadata["project"]) for r in memory._active()] == [
            (memory_id, first["payload"]["project"])
        ]
    finally:
        memory.close()


@pytest.mark.parametrize("compact", [False, True])
def test_event_bound_to_first_project_across_restart_and_forget(compact):
    first, changed = _note(), _note("Proyecto Boreal")
    text = first["payload"]["text"].encode()
    aurora, boreal = [Scope("fixture", row["payload"]["project"]) for row in (first, changed)]
    key, second_key = [
        remote_device_api._digest(client, first["event_id"]) for client in ("c1", "c2")
    ]
    secret = bytes(range(32))
    store = OriginalBindings(secret, compact=compact)
    try:
        accepted = admit_note(store, aurora, key, text)
        assert accepted.status == "stored" and accepted.original is not None
        image = store.snapshot()
    finally:
        store.close()

    restored = OriginalBindings(secret, image)  # Restart on the current lab image, not a backup.
    try:
        assert admit_note(restored, aurora, key, text).status == "duplicate"
        for scope, body in [(boreal, text), (aurora, text + b"!"), (boreal, text + b"!")]:
            refused = admit_note(restored, scope, key, body)
            assert refused.status == "unavailable" and refused.original is None
        assert restored.forget_note(accepted.original)
        assert admit_note(restored, aurora, key, text).original is None
        assert admit_note(restored, boreal, key, text).original is None
        independent = admit_note(restored, boreal, second_key, text)
        assert independent.status == "stored" and independent.original is not None
        assert restored.read(boreal, independent.original.revision_id,
                             allowed=frozenset({independent.original})) == text
        assert restored.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 1
        after_forget = restored.snapshot()
    finally:
        restored.close()
    reopened = OriginalBindings(secret, after_forget)
    try:
        assert admit_note(reopened, boreal, key, text).original is None
        assert admit_note(reopened, boreal, second_key, text).status == "duplicate"
    finally:
        reopened.close()


def test_failed_body_write_does_not_leave_project_pin(monkeypatch):
    note = _note()
    key = remote_device_api._digest("c1", note["event_id"])
    secret = bytes(range(32))
    store = OriginalBindings(secret, compact=True)

    def cut(*_):
        raise OSError("fixture: failed body write")

    try:
        with monkeypatch.context() as fault:
            fault.setattr(store, "_bind_body", cut)
            with pytest.raises(OSError, match="failed body write"):
                admit_note(store, Scope("fixture", "A"), key, b"fixture")
        assert store.db.execute("SELECT COUNT(*) FROM device_event_scopes").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 0
        assert admit_note(store, Scope("fixture", "B"), key, b"fixture").status == "stored"
    finally:
        store.close()
