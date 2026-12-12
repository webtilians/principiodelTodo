import base64
import pytest
from src.infinito3 import remote_photo_requests as photos
from src.infinito3 import remote_apps

JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 100
ENCODED = base64.b64encode(JPEG).decode()
REF = "abcdef1234567890"
STAMP = "2026-12-04T00:15:00+01:00"


def test_full_ephemeral_cycle_and_isolation(monkeypatch):
    monkeypatch.setattr(photos.remote_photo_push, "wake", lambda _: None)
    now = [0]
    broker = photos.Requests(clock=lambda: now[0], timers=False)
    created = broker.create("owner", "agent", "2026-12-04", "Europe/Madrid")
    rid = created["request_id"]
    assert created["state"] == "pending"
    assert broker.create("owner", "agent", "2026-12-04", "Europe/Madrid")["request_id"] == rid
    assert broker.poll("another", "phone") is None
    assert broker.poll("owner", "phone")["request_id"] == rid
    assert broker.poll("owner", "other-phone") is None
    with pytest.raises(photos.Invalid):
        broker.upload("owner", "other-phone", rid, REF, STAMP, ENCODED)
    with pytest.raises(photos.Invalid):
        broker.upload("owner", "phone", rid, REF, "2026-12-03T22:59:59Z", ENCODED)
    with pytest.raises(photos.Invalid):
        broker.upload("owner", "phone", rid, REF, STAMP, "not-base64")
    result = broker.upload("owner", "phone", rid, REF, STAMP, ENCODED)
    assert result["images"] == [{"ref": REF, "created_at": STAMP}]
    assert broker.upload("owner", "phone", rid, REF, STAMP, ENCODED) == result
    with pytest.raises(photos.Invalid):
        broker.fetch("owner", "agent", rid, REF)
    assert broker.finish("owner", "phone", rid)["state"] == "ready"
    assert broker.fetch("owner", "agent", rid, REF) == (STAMP, JPEG)
    for account, client in [("another", "agent"), ("owner", "other-agent")]:
        with pytest.raises(photos.Invalid):
            broker.status(account, client, rid)
        with pytest.raises(photos.Invalid):
            broker.fetch(account, client, rid, REF)
        with pytest.raises(photos.Invalid):
            broker.release(account, client, rid)
    assert broker.release("owner", "agent", rid)["state"] == "released"
    assert broker.jobs == {}
    with pytest.raises(photos.Invalid):
        broker.fetch("owner", "agent", rid, REF)
    rid = broker.create("owner", "agent", "2026-12-04")["request_id"]
    now[0] += photos.TTL
    with pytest.raises(photos.Invalid):
        broker.status("owner", "agent", rid)
    assert not broker.jobs


def test_limits_and_dst(monkeypatch):
    monkeypatch.setattr(photos.remote_photo_push, "wake", lambda _: None)
    broker = photos.Requests(timers=False)
    start, end = photos.interval("2026-03-29", "Europe/Madrid")
    assert end - start == 23 * 3600
    for day, zone, limit in [("bad", "UTC", 1), ("2026-12-04", "unknown", 1),
                             ("2026-12-04", "UTC", 51), ("2026-12-04", "UTC", True)]:
        with pytest.raises(photos.Invalid):
            broker.create("owner", "agent", day, zone, limit)
    rid = broker.create("owner", "agent", "2026-12-04", "Europe/Madrid", 1)["request_id"]
    broker.poll("owner", "phone")
    monkeypatch.setattr(photos, "MAX_RAM", 1)
    with pytest.raises(photos.Invalid, match="temporary_capacity"):
        broker.upload("owner", "phone", rid, REF, STAMP, ENCODED)
    monkeypatch.setattr(photos, "MAX_RAM", 1024)
    broker.upload("owner", "phone", rid, REF, STAMP, ENCODED)
    with pytest.raises(photos.Invalid):
        broker.upload("owner", "phone", rid, "abcdef1234567891", STAMP, ENCODED)
    broker.finish("owner", "phone", rid, skipped=0, truncated=True)
    assert broker.status("owner", "agent", rid)["truncated"]


def test_request_tools_require_full_app_permission():
    for tool in ("photo_request", "photo_request_status", "photo_fetch", "photo_release"):
        assert not remote_apps.allowed("read", tool)
        assert not remote_apps.allowed("add", tool)
        assert remote_apps.allowed("all", tool)
