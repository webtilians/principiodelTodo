"""Isolated current device writer as a provenance boundary for AMS-DEV."""

from observatory.ams_shadow_source_replay import Grant, compare
from tests.test_remote_devices_api_v3 import NOW, event, on_the_server, remote_device_api


def _position():
    # Test fixture only; no live device or personal history.
    return event("phone.place", "place", end=NOW, seconds=0,
                 payload={"lat": 12.25, "lon": -13.25, "accuracy": 8})


def test_same_signin_replay_has_no_second_candidate_even_without_registry(tmp_path):
    memory, folder, key, submit = on_the_server(tmp_path)
    try:
        position = _position()
        status, first, _ = submit(position)
        assert status == 200 and first["saved"]
        rid = first["memory_id"]
        repeat = {"saved": True, "duplicate": True, "memory_id": rid}
        for _ in range(8):
            assert submit(position) == (200, repeat, 0)
        # Clear only the generated temporary fixture, not the memory.
        remote_device_api._write(folder, key, "ana", {"devices": {}, "seen": {}})
        assert submit(position) == (200, repeat, 0)
        assert [row.id for row in memory._active()] == [rid]
        row = memory.store.get(rid)
        grants = {rid: Grant("fixture", verified_origin=("c1", row.metadata["event"], "1"))}
        result = compare(memory.store, row.content, "fixture", grants, byte_budget=4096)
        assert set(result.values()) == {(rid,)}
    finally:
        memory.close()


def test_same_words_from_independent_signins_keep_both_originals(tmp_path):
    memory, _, _, submit = on_the_server(tmp_path)
    try:
        position = _position()
        grants = {}
        ids = []
        for client, payload in [("c1", position), ("c2", {**position, "device_id": "test-device-002"})]:
            status, response, _ = submit(payload, client=client)
            assert status == 200 and response["saved"] and not response.get("duplicate")
            rid = response["memory_id"]
            row = memory.store.get(rid)
            grants[rid] = Grant("fixture", verified_origin=(client, row.metadata["event"], "1"))
            ids.append(rid)
        one, two = [memory.store.get(rid) for rid in ids]
        assert one.content == two.content and one.id != two.id
        assert one.metadata["event"] != two.metadata["event"]
        result = compare(memory.store, one.content, "fixture", grants, byte_budget=4096)
        assert set(result["plain"]) == set(result["verified_replay"]) == set(ids)
        assert len(result["text_only"]) == 1
        assert {row.id for row in memory._active()} == set(ids)
    finally:
        memory.close()


def _note(project="Proyecto Aurora"):
    return event("note", "text", origin="declared", end=NOW,
                 payload={"text": "La caja de prueba queda en el estante del fondo.", "project": project})


def test_baseline_same_text_device_notes_collapse_before_ranking(tmp_path):
    """Diagnostic of the current admission path, not desired behavior."""
    memory, folder, key, submit = on_the_server(tmp_path)
    try:
        first, second = _note(), {**_note(), "device_id": "test-device-002"}
        a, b = submit(first, client="c1"), submit(second, client="c2")
        assert a[0] == b[0] == 200 and a[1]["saved"] and b[1]["saved"]
        assert not a[1].get("duplicate") and not b[1].get("duplicate")
        [row] = memory._active()
        assert a[1]["memory_id"] == b[1]["memory_id"] == row.id
        # The delivery receipts distinguish the events, but the memory only
        # exposes its first event key and reinforcement count.
        history = remote_device_api.read(folder, key, "ana")["seen"]
        assert len(history) == 2 and {entry[1] for entry in history.values()} == {row.id}
        assert {entry[3] for entry in history.values()} == {"c1", "c2"}
        first_key = next(k for k, entry in history.items() if entry[3] == "c1")
        assert row.metadata["event"] == first_key
        assert row.metadata["reinforcement_count"] == 1
        grants = {row.id: Grant("fixture", verified_origin=("c1", first_key, "1"))}
        assert set(compare(memory.store, row.content, "fixture", grants, byte_budget=4096).values()) == {(row.id,)}
    finally:
        memory.close()


def test_baseline_distinct_projects_keep_equal_note_text_separate(tmp_path):
    memory, _, _, submit = on_the_server(tmp_path)
    try:
        a = submit(_note(), client="c1")
        b = submit({**_note("Proyecto Boreal"), "device_id": "test-device-002"}, client="c2")
        assert a[0] == b[0] == 200
        assert a[1]["memory_id"] != b[1]["memory_id"]
        assert {row.metadata["project"] for row in memory._active()} == {"Proyecto Aurora", "Proyecto Boreal"}
    finally:
        memory.close()


def test_sealed_note_retry_without_receipt_checks_exact_provenance(tmp_path):
    """Distinguish a known saved event from a distinct collapsed event after response loss."""
    import json
    from unittest.mock import patch

    import pytest
    from src.infinito3.remote import SealedMemories
    from src.infinito3.remote_accounts import Accounts
    from src.infinito3.remote_devices import Pace
    from tests.test_remote_devices_api_v3 import scope_of

    accounts = Accounts(tmp_path)
    key, _ = accounts.create("ana", "isolated temporary AMS fixture")
    folder = accounts.memory_folder("ana")
    a, b = _note(), {**_note(), "device_id": "test-device-002"}

    def submit(payload, client):
        return remote_device_api.handle(
            folder=folder, key=key, account="ana", client_id=client, device=client,
            scopes=scope_of().split(), raw=json.dumps(payload).encode(), lang="es",
            pace=Pace(), now=NOW.timestamp(),
            use=lambda action, writes=True: SealedMemories(accounts).use("ana", key, action, writes=writes),
        )

    def rows():
        return SealedMemories(accounts).use(
            "ana", key, lambda memory: [(r.id, r.metadata) for r in memory._active()], writes=False
        )

    def no_receipt(*args, **kwargs):
        raise OSError("fixture: registry did not commit")

    with patch.object(remote_device_api, "_write", side_effect=no_receipt), pytest.raises(OSError):
        submit(a, "c1")
    [(rid, metadata_a)] = rows()
    assert not remote_device_api.read(folder, key, "ana")["seen"]
    assert submit(a, "c1") == (200, {"saved": True, "duplicate": True, "memory_id": rid}, 0)
    assert rows() == [(rid, metadata_a)]

    with patch.object(remote_device_api, "_write", side_effect=no_receipt), pytest.raises(OSError):
        submit(b, "c2")
    [(only_id, metadata_b)] = rows()
    assert only_id == rid and metadata_b["event"] == metadata_a["event"]
    assert metadata_b["reinforcement_count"] == 1
    assert len(remote_device_api.read(folder, key, "ana")["seen"]) == 1

    status, recovered, _ = submit(b, "c2")
    assert status == 200 and recovered["saved"] and recovered["memory_id"] == rid
    assert not recovered.get("duplicate")
    [(still_id, replayed)] = rows()
    assert still_id == rid and replayed["event"] == metadata_a["event"]
    assert replayed["reinforcement_count"] == 2  # A retry cannot reconstruct B's original event from the seal.
    assert submit(b, "c2") == (200, {"saved": True, "duplicate": True, "memory_id": rid}, 0)
    assert rows() == [(still_id, replayed)]
