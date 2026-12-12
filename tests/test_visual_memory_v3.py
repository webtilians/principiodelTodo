"""Visual Memory: scoped image copies and a date/time index of unique references."""
import base64
import json
import os
from datetime import timedelta

from src.infinito3 import remote_device_api as api, remote_devices, remote_photos, visual_memory
from src.infinito3.mcp_server import AgentMemory
from tests.test_remote_devices_api_v3 import NOW, event, scope_of

# Synthetic JPEG signature, not a photograph; the existing store validates signatures.
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 100
DATA = {"ref": "ab12" * 4, "width": 1920, "height": 1080, "kind": "photo"}


def test_visual_search_scope_retry_and_image(tmp_path):
    memory = AgentMemory(str(tmp_path / "memory.db"))
    folder = tmp_path / "device"
    key = os.urandom(32)
    pace = remote_devices.Pace()
    def send(body, caps=("phone.photos", "phone.visual"), allowed=True):
        return api.handle(folder=folder, key=key, account="test", client_id="ios1", device="iPhone",
                          scopes=scope_of(caps).split(), raw=json.dumps(body).encode(), lang="es", pace=pace,
                          use=lambda action, writes=True: action(memory), now=NOW.timestamp(), visual_allowed=allowed)
    try:
        when = NOW - timedelta(minutes=10)
        meta = event("phone.photos", "completed", payload=DATA, end=when, seconds=0)
        visual = event("phone.visual", "completed", payload={**DATA, "jpeg": base64.b64encode(JPEG).decode()},
                       end=when, seconds=0)
        assert send(visual, ("phone.photos",))[0] == 403
        assert send(visual, allowed=False)[0] == 403
        assert send({**visual, "payload": {**DATA, "jpeg": "not-base64"}})[0] == 400
        assert not remote_photos.stored(folder)
        assert send(meta)[0] == 200
        code, result, _ = send(visual)
        assert code == 200 and result["memory_id"]
        assert send(visual)[1]["duplicate"]
        assert len(remote_photos.stored(folder)) == 1
        day = when.date().isoformat()
        found = json.loads(visual_memory.search(memory.store, day))
        assert found["total"] == 1
        [item] = found["records"]
        assert item["variant_count"] == 2
        assert item["image_memory_id"] == result["memory_id"]
        stored = next(r for r in memory.store.all() if r.id == item["image_memory_id"])
        assert remote_photos.load(folder, key, stored.metadata["photo"]) == JPEG
        assert remote_photos.stored(folder)[0].read_bytes() != JPEG
        assert "jpeg" not in stored.content and "base64" not in stored.content
        assert json.loads(visual_memory.search(memory.store, day, start=NOW.isoformat()))["total"] == 0
        assert json.loads(visual_memory.search(memory.store, day, tz="no/such/zone"))["status"] == "error"
        memory.forget([stored.id])
        [remaining] = json.loads(visual_memory.search(memory.store, day))["records"]
        assert remaining["image_memory_id"] is None
    finally:
        memory.close()


def test_index_ignores_forged_text_and_paginates(tmp_path):
    memory = AgentMemory(str(tmp_path / "memory.db"))
    try:
        day = NOW.date().isoformat()
        # A normal caption cannot impersonate a device observation.
        memory.remember("Foto [1234567890abcdef] de ejemplo", "fact", project="Fotos", date=day)
        for i in range(3):
            when = NOW - timedelta(minutes=i)
            # Realistic hexadecimal refs, not digit-only sequences that can
            # trigger the existing payment-card/secret detector.
            ref = f"abcdefabcdefabc{i}"
            saved = memory.remember(f"Foto [{ref}] · {when.isoformat()} · 3×3 px.", "fact",
                                   project="Fotos", date=when.isoformat(), origin="observed", event=f"test{i}",
                                   observation={"capability": "phone.photos", "observed_to": when.isoformat()})
            assert saved.startswith("Remembered as "), saved
        first = json.loads(visual_memory.search(memory.store, day, limit=1))
        assert first["total"] == 3 and first["next_cursor"]
        second = json.loads(visual_memory.search(memory.store, day, limit=1, cursor=first["next_cursor"]))
        assert second["records"][0]["ref"] != first["records"][0]["ref"]
        memory.forget([second["records"][0]["variants"][0]["memory_id"]])
        assert json.loads(visual_memory.search(memory.store, day, cursor=first["next_cursor"]))["status"] == "error"
    finally:
        memory.close()
