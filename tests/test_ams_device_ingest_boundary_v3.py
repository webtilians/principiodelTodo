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
