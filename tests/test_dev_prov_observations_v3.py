"""DEV only: store and project write observations without altering prod interfaces."""

import json
import re

import pytest

from infinito3.mcp_server import AgentMemory
from infinito3.persistent_memory import SQLiteCognitiveMemoryStore


PROJECT = "DevFanal"
TEXT = "El módulo Fanal exporta la previsión semanal."
OTHER = "Fanal revisa semanalmente la previsión de inventario."
NOISE = "El proyecto guarda un glosario de eventos."
DRAFT = ("Fixture Draft", "fixture:draft")
PORTAL = ("Fixture Portal", "fixture:manual-change")
UNKNOWN_SOURCE = (DRAFT[0], None)
LIMIT = 4


def pair(metadata):
    return [metadata.get("author"), metadata.get("source") or None]


class ObservationStore(SQLiteCognitiveMemoryStore):
    """Lab shim. Capture pairs atomically inside the existing write transaction."""

    def add(self, record, *, alone=False):
        record.metadata["dev_observations"] = [pair(record.metadata)]
        return super().add(record, alone=alone)

    def _reinforce(self, row, incoming):
        first = json.loads(row["metadata_json"] or "{}")
        observations = first.get("dev_observations")
        legacy = observations is None or first.get("dev_legacy_unverified", False)
        observations = [] if observations is None else observations
        overflow = first.get("dev_overflow", False)
        variant = first.get("dev_variant_withheld", False)
        if incoming.content != row["content"]:
            # The default store can merge similar or normalized text. That
            # doesn't make the incoming source a witness of this exact wording.
            variant = True
        elif (seen := pair(incoming.metadata)) not in observations:
            if len(observations) < LIMIT:
                observations.append(seen)
            else:
                overflow = True
        updated = super()._reinforce(row, incoming)
        updated.metadata.update(
            dev_observations=observations,
            dev_legacy_unverified=legacy,
            dev_overflow=overflow,
            dev_variant_withheld=variant,
        )
        # No field blending for legacy readers. Keep their first fields as-is;
        # the lab's new reader deliberately excludes them as unverified.
        for key in ("author", "source"):
            if key in first:
                updated.metadata[key] = first[key]
            else:
                updated.metadata.pop(key, None)
        self._conn.execute(
            "UPDATE memories SET metadata_json = ? WHERE id = ?",
            (json.dumps(updated.metadata, ensure_ascii=False), updated.id),
        )
        return updated


def remember(memory, observation, text=TEXT):
    app, source = observation
    reply = memory.remember(text, project=PROJECT, kind="fact", author=app,
                            source=source, date="2026-03-03")
    assert reply.startswith("Remembered as ")
    return reply.split()[2].rstrip(".")


def project_exact(memory, memory_id):
    # The existing active-only check stays authoritative. The projection is
    # lab-only and intentionally does not display legacy scalar app/source.
    if not json.loads(memory.get_memory(memory_id))["found"]:
        return None
    row = memory.store.get(memory_id)
    meta = row.metadata
    return {
        "id": row.id,
        "text": row.content,
        "observations": [tuple(value) for value in meta.get("dev_observations", [])],
        "legacy_unverified": meta.get("dev_legacy_unverified", "dev_observations" not in meta),
        "overflow": meta.get("dev_overflow", False),
        "variant_withheld": meta.get("dev_variant_withheld", False),
    }


def project_recall(memory):
    output = memory.recall("Fanal previsión semanal inventario", limit=2, project=PROJECT)
    # Use the actual retrieval result to keep ranking and slot budget fixed.
    ids = re.findall(r"(?m)^\[([^\]\n]+)\] ", output)
    return [project_exact(memory, memory_id) for memory_id in ids]


@pytest.mark.parametrize(
    "first,second,expected_baseline",
    [(DRAFT, PORTAL, DRAFT), (PORTAL, DRAFT, PORTAL),
     (UNKNOWN_SOURCE, PORTAL, (DRAFT[0], PORTAL[1])),
     (DRAFT, DRAFT, DRAFT)],
    ids=("draft-first", "manual-first", "unsourced-first", "exact-replay"),
)
def test_identical_writes(tmp_path, first, second, expected_baseline):
    outcomes = []
    for store_class in (SQLiteCognitiveMemoryStore, ObservationStore):
        filename = str(tmp_path / f"{store_class.__name__}.db")
        memory = AgentMemory(store=store_class(path=filename))
        try:
            item = remember(memory, first)
            assert remember(memory, second) == item
            remember(memory, PORTAL, OTHER)
            remember(memory, PORTAL, NOISE)
        finally:
            memory.close()
        memory = AgentMemory(store=store_class(path=filename))
        try:
            rows = project_recall(memory)
            assert len(rows) == 2 and NOISE not in repr(rows)
            picked = next(row for row in rows if row["id"] == item)
            assert picked == project_exact(memory, item)
            outcomes.append([row["text"] for row in rows])
            if store_class is ObservationStore:
                assert picked["observations"] == list(dict.fromkeys((first, second)))
                assert not picked["legacy_unverified"] and not picked["overflow"]
                assert all(row["observations"] for row in rows)
            else:
                raw = json.loads(memory.get_memory(item))["memory"]
                assert (raw["author"], raw["source"] or None) == expected_baseline
        finally:
            memory.close()
    assert outcomes[0] == outcomes[1]


def test_legacy_is_not_promoted(tmp_path):
    path = str(tmp_path / "legacy.db")
    baseline = AgentMemory(path)
    try:
        item = remember(baseline, UNKNOWN_SOURCE)
        assert remember(baseline, PORTAL) == item
    finally:
        baseline.close()
    memory = AgentMemory(store=ObservationStore(path=path))
    try:
        assert remember(memory, PORTAL) == item
        result = project_recall(memory)[0]
        assert result["legacy_unverified"] and result["observations"] == [PORTAL]
        assert DRAFT[0] not in repr(result)
    finally:
        memory.close()


def test_bounded_overflow_and_replay():
    memory = AgentMemory(store=ObservationStore(path=":memory:"))
    try:
        pairs = [(f"Fixture {n}", f"fixture:scope-{n}") for n in range(5)]
        ids = {remember(memory, observation) for observation in pairs + pairs}
        (item,) = ids
        (row,) = project_recall(memory)
        assert row == project_exact(memory, item)
        assert row["observations"] == pairs[:LIMIT] and row["overflow"]
        assert pairs[-1] not in row["observations"]
    finally:
        memory.close()


def test_collapsed_variation_does_not_witness_exact_words():
    memory = AgentMemory(store=ObservationStore(path=":memory:"))
    try:
        item = remember(memory, DRAFT)
        assert remember(memory, PORTAL, TEXT.replace(" ", "  ")) == item
        row = project_exact(memory, item)
        assert row["variant_withheld"] and row["observations"] == [DRAFT]
    finally:
        memory.close()


def test_actual_encrypted_backup_and_active_forget(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from infinito3 import remote, remote_backup

    monkeypatch.setattr(remote, "SQLiteCognitiveMemoryStore", ObservationStore)
    key = bytes(32)  # fixed, synthetic test key, never for a real account
    person = "dev-fanal"

    class Owners:
        def __init__(self, base):
            self.base = base

        def memory_folder(self, name):
            return self.base / "accounts" / name

    def service(base):
        return remote.SealedMemories(Owners(base))

    def copy_and_open(base, name):
        destination = tmp_path / name
        archives = destination / "archives"
        remote_backup.backup(base, archives)
        archive, = archives.glob("*.tar.gz")
        assert "1 sealed memories" in remote_backup.verify(archive)
        restored = destination / "restore"
        remote_backup.restore(archive, restored)
        return service(restored)

    active = tmp_path / "active"
    sealed = service(active)
    item = sealed.use(person, key, lambda mem: remember(mem, DRAFT), writes=True)
    assert sealed.use(person, key, lambda mem: remember(mem, PORTAL), writes=True) == item
    before = copy_and_open(active, "before")
    assert before.use(person, key, project_recall, writes=False)[0]["observations"] == [DRAFT, PORTAL]
    assert sealed.use(person, key, lambda mem: mem.forget([item]), writes=True).startswith("Deleted 1 ")
    assert sealed.use(person, key, project_recall, writes=False) == []
    image = sealed.read(person, key)
    assert all(source.encode() not in image for _, source in (DRAFT, PORTAL))
    after = copy_and_open(active, "after")
    assert after.use(person, key, project_recall, writes=False) == []
    # The pre-forget archive is independent; it still has both observations.
    assert before.use(person, key, project_recall, writes=False)[0]["observations"] == [DRAFT, PORTAL]
