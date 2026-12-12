import json

from src.infinito3 import people_memory as pm, remote_apps
from src.infinito3.mcp_server import AgentMemory
from src.infinito3.types import MemoryKind, MemoryRecord


def result(value):
    return json.loads(value)


def photo(memory, ref="0123456789abcdef", stamp="2026-12-12T10:00:00+01:00", copy=False):
    metadata = {
        "origin": "observed", "event": ref,
        "device_observation": {"capability": "phone.photos", "observed_to": stamp},
    }
    if copy:
        metadata["photo"] = "sample-photo"
    return memory.store.add(MemoryRecord(
        content=f"Fotos: Foto [{ref}] · {stamp} · 3024×4032 px.",
        kind=MemoryKind.SEMANTIC, importance=.9, metadata=metadata), alone=True)


def test_confirmed_labels_and_duplicate_variants(tmp_path):
    memory = AgentMemory(str(tmp_path / "a.db"))
    try:
        person = result(pm.create(memory, "  Ana  ", "test"))
        assert person["status"] == "ok"
        pid = person["person_id"]
        assert result(pm.create(memory, "ana"))["person_id"] == pid
        assert result(pm.create(memory, "\nAna"))["status"] == "error"
        first = photo(memory)
        duplicate = photo(memory, copy=True)
        other = photo(memory, ref="fedcba9876543210")
        one = result(pm.tag(memory, pid, first.id))
        assert one["status"] == "ok"
        assert result(pm.tag(memory, pid, duplicate.id))["tag_id"] == one["tag_id"]
        assert result(pm.tag(memory, pid, other.id))["existing"] is False
        listing = result(pm.search(memory, pid, limit=1))
        assert listing["total"] == 2 and listing["next_offset"] == 1
        assert listing["records"][0]["evidence"] == "user_confirmed_label"
        assert result(pm.search(memory, pid, offset=1, limit=1))["next_offset"] is None
        assert result(pm.search(memory))["records"] == [{"person_id": pid, "name": "Ana"}]
        assert result(pm.tag(memory, pid, pid))["reason"] == "unknown_photo"
        assert result(pm.search(memory, limit=0))["status"] == "error"
    finally:
        memory.close()


def test_isolation_and_purge(tmp_path):
    a = AgentMemory(str(tmp_path / "a.db"))
    b = AgentMemory(str(tmp_path / "b.db"))
    try:
        person = result(pm.create(a, "Persona A"))["person_id"]
        p = photo(a)
        q = photo(a, ref="fedcba9876543210")
        tag = result(pm.tag(a, person, p.id))["tag_id"]
        tag2 = result(pm.tag(a, person, q.id))["tag_id"]
        assert result(pm.search(b, person))["reason"] == "unknown_person"
        other = result(pm.create(b, "Persona A"))["person_id"]
        assert result(pm.tag(b, other, p.id))["reason"] == "unknown_photo"
        a.store.purge([p.id])
        assert a.store.get(tag) is None
        assert a.store.get(person) is not None
        assert result(pm.search(a, person))["total"] == 1
        a.store.purge([person])
        assert a.store.get(tag2) is None
        assert a.store.get(q.id) is not None
        assert result(pm.search(a))["total"] == 0
    finally:
        a.close()
        b.close()


def test_permissions():
    assert remote_apps.allowed("read", "people_search")
    assert not remote_apps.allowed("read", "people_create")
    assert not remote_apps.allowed("read", "people_tag_photo")
    assert remote_apps.allowed("add", "people_tag_photo")
    assert not remote_apps.allowed("add", "forget")
