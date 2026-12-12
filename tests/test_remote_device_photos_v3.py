"""FOTO-2..5: synthetic photo observations, isolated from the real photo library."""
import json
import os
from datetime import timedelta

import pytest

from src.infinito3 import device_timeline, remote_device_api as api, remote_devices
from src.infinito3.mcp_server import AgentMemory
from tests.test_remote_devices_api_v3 import NOW, event, scope_of

CAP = "phone.photos"
DATA = {"ref": "ab12" * 4, "width": 1920, "height": 1080, "kind": "photo"}


@pytest.fixture
def photos(tmp_path):
    memory = AgentMemory(str(tmp_path / "memory.db"))
    pace = remote_devices.Pace()
    key = os.urandom(32)

    def send(body, caps=(CAP,)):
        return api.handle(folder=tmp_path / "device", key=key, account="test", client_id="ios1",
                          device="iPhone", scopes=scope_of(caps).split(), raw=json.dumps(body).encode(),
                          lang="es", pace=pace, use=lambda action, writes=True: action(memory), now=NOW.timestamp())

    yield memory, send
    memory.close()


def photo(at=NOW, **fields):
    return event(CAP, "completed", payload={**DATA, **fields}, end=at, seconds=0)


def test_photo_scope_history_retry_and_attribution(photos):
    memory, send = photos
    old = NOW - timedelta(days=4000)
    body = photo(old, lat=36.123456, lon=-4.2389, labels="bicycle", ocr="Taller de bicicletas")
    assert send(body, ["note", "phone.visit"])[0] == 403
    code, saved, _ = send(body)
    assert code == 200 and saved["memory_id"]
    assert send(body)[1]["duplicate"]
    [record] = memory._active()
    assert record.metadata["said_at"] == old.isoformat()
    assert record.metadata["origin"] == "observed"
    assert record.metadata["project"] == "Fotos"
    assert "36.1235" in record.content and "Taller de bicicletas" in record.content
    assert "Etiquetas posibles" in record.content
    assert "fototeca" in record.metadata["source"]
    assert send(event("note", "text", origin="declared", payload={"text": "old"}, end=old), ["note"])[0] == 400


@pytest.mark.parametrize("bad", [{"width": True}, {"height": 0}, {"lat": 3}, {"lon": -181, "lat": 0},
                                 {"kind": "video"}, {"ocr": "x" * 1001}, {"labels": "a\nb"},
                                 {"ref": "raw-local-id"}, {"image": "raw"}, {"lat": 3, "lon": float("nan")}])
def test_reject_invalid_photos(photos, bad):
    memory, send = photos
    assert send(photo(**bad))[0] == 400
    assert not list(memory._active())


def test_no_photos_as_location_and_only_link_overlapping_visit(photos):
    memory, send = photos
    moment = NOW - timedelta(seconds=120)
    saved = send(photo(moment))[1]
    day = NOW.date().isoformat()
    def timeline():
        return json.loads(device_timeline.read_day(memory.store, day))

    assert timeline()["total"] == 0
    visit = event("phone.visit", "completed", end=NOW, seconds=600,
                  payload={"lat": 36.721234, "lon": -4.421267, "accuracy": 45})
    assert send(visit, ["phone.visit"])[0] == 200
    assert send(photo(NOW, ref="abcd" * 4))[0] == 200
    result = timeline()
    assert result["total"] == 1
    assert result["records"][0]["coincident_photos"]["memory_ids"] == [saved["memory_id"]]
    assert result["day_summary"]["visit_interval_seconds"] == 600
    memory.forget([saved["memory_id"]])
    assert "coincident_photos" not in timeline()["records"][0]


def test_invalid_interval_or_origin(photos):
    _, send = photos
    assert send(event(CAP, "completed", end=NOW, seconds=1, payload=DATA))[0] == 400
    assert send({**photo(), "origin": "declared"})[0] == 400
    assert send(photo(NOW + timedelta(days=1)))[0] == 400
