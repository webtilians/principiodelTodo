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


def test_shadow_qualified_note_events_survive_seal_without_receipt_registry(tmp_path):
    """Same constructed inputs as the baseline, durable note identities at the boundary."""
    import pytest
    from observatory.ams_note_event_shadow import capture
    from observatory.ams_original_bindings import OriginalBindings, Scope
    from src.infinito3.remote import SealedMemories
    from src.infinito3.remote_accounts import Accounts

    root = tmp_path / "shadow"
    accounts = Accounts(root)
    key, _ = accounts.create("ana", "isolated temporary AMS fixture")
    sealed = SealedMemories(accounts)
    scope = Scope("ana", "Proyecto Aurora")
    a = _note()
    payload = a["payload"]["text"].encode()
    # Use the same raw event UUID and bytes in both fixtures, but separate
    # authorized sign-ins. Only the server-derived qualified key differs.
    ka, kb = [remote_device_api._digest(client, a["event_id"]) for client in ("c1", "c2")]
    assert ka != kb
    with pytest.raises(ValueError):
        capture(None, scope, a["event_id"], payload)  # Raw device UUID is not the server key.
    first = OriginalBindings(key, compact=True)
    try:
        ra = capture(first, scope, ka, payload)
        rb = capture(first, scope, kb, payload)
        assert ra is not None and rb is not None and ra != rb
        sealed.write("ana", key, first.snapshot())
    finally:
        first.close()

    assert remote_device_api.read(accounts.memory_folder("ana"), key, "ana")["seen"] == {}
    reopened = OriginalBindings(key, sealed.read("ana", key))
    try:
        assert capture(reopened, scope, ka, payload) == ra
        assert capture(reopened, scope, kb, payload) == rb
        assert capture(reopened, scope, kb, payload + b"!") is None
        assert reopened.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 2
        assert reopened.db.execute("SELECT COUNT(*) FROM bodies").fetchone()[0] == 1
        assert reopened.read(scope, ra.revision_id, allowed=frozenset({ra})) == payload
        assert reopened.read(scope, rb.revision_id, allowed=frozenset({rb})) == payload
        assert reopened.read(scope, rb.revision_id, allowed=frozenset({ra})) is None
        assert reopened.forget_note(ra)
        assert capture(reopened, scope, ka, payload) is None
        assert reopened.read(scope, rb.revision_id, allowed=frozenset({rb})) == payload
    finally:
        reopened.close()


def test_late_remember_hook_does_not_backfill_already_delivered_notes(tmp_path, monkeypatch):
    from observatory.ams_note_event_shadow import bound_note, capture
    from observatory.ams_original_bindings import OriginalBindings, Scope

    memory, folder, key, submit = on_the_server(tmp_path)
    shadow = OriginalBindings(key, compact=True)
    scope = Scope("ana", "Proyecto Aurora")
    a, b = _note(), {**_note(), "device_id": "test-device-002"}
    try:
        _, pa, _ = submit(a, "c1")
        _, pb, _ = submit(b, "c2")
        assert pa["saved"] and pb["saved"] and pa["memory_id"] == pb["memory_id"]
        rid = pa["memory_id"]
        ordinary = memory.remember

        def observe(statement, kind, source, project, date, author, *, origin, event):
            receipt = ordinary(statement, kind, source, project, date, author, origin=origin, event=event)
            if project == scope.project and receipt.startswith("Remembered as "):
                assert capture(shadow, scope, event, statement.encode()) is not None
            return receipt

        monkeypatch.setattr(memory, "remember", observe)
        duplicate = (200, {"saved": True, "duplicate": True, "memory_id": rid}, 0)
        assert submit(a, "c1") == submit(b, "c2") == duplicate
        assert shadow.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 0

        remote_device_api._write(folder, key, "ana", {"devices": {}, "seen": {}})
        assert submit(a, "c1") == duplicate  # Found on the saved note; still bypasses the callback.
        assert shadow.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 0
        code, retried, _ = submit(b, "c2")
        assert code == 200 and retried["saved"] and not retried.get("duplicate")
        # Only the later observed delivery of B is recorded. No inferred history for A or B.
        original = bound_note(scope, remote_device_api._digest("c2", b["event_id"]))
        assert shadow.read(scope, original.revision_id, allowed=frozenset({original})) == b["payload"]["text"].encode()
        assert shadow.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 1
        assert submit(b, "c2") == duplicate
    finally:
        shadow.close()
        memory.close()


def test_duplicate_note_receipt_is_not_evidence_of_retried_bytes_or_project(tmp_path):
    """Retry after a client's pending draft changed: don't infer that the draft was saved."""
    memory, folder, key, submit = on_the_server(tmp_path)
    try:
        note = _note()
        code, first, _ = submit(note)
        assert code == 200 and first["saved"]
        rid = first["memory_id"]
        [before] = memory._active()
        changed = {
            **note,
            "payload": {"text": "El embalaje de prueba está vacío.", "project": "Proyecto Boreal"},
        }
        receipt = (200, {"saved": True, "duplicate": True, "memory_id": rid}, 0)
        assert submit(changed) == receipt
        # The persisted event key, even without the cache, has the same narrow semantics.
        remote_device_api._write(folder, key, "ana", {"devices": {}, "seen": {}})
        assert submit(changed) == receipt
        [after] = memory._active()
        assert after.id == before.id == rid and after.content == before.content
        assert after.metadata["project"] == "Proyecto Aurora"
        assert changed["payload"]["text"] not in after.content
    finally:
        memory.close()


def test_fixture_receipt_in_same_sealed_image_keeps_retry_from_reinforcing_twice(tmp_path):
    """Use one sealed replacement for the memory and its prospective event receipt."""
    import json
    from hashlib import sha256
    from unittest.mock import patch

    import pytest
    from src.infinito3.remote import SealedMemories
    from src.infinito3.remote_accounts import Accounts
    from src.infinito3.remote_devices import Pace
    from tests.test_remote_devices_api_v3 import scope_of

    accounts = Accounts(tmp_path)
    key, _ = accounts.create("ana", "isolated temporary AMS fixture")
    folder = accounts.memory_folder("ana")
    sealed = SealedMemories(accounts)
    a, b = _note(), {**_note(), "device_id": "test-device-002"}

    def admit(action, writes=True, *, interrupt=False):
        def shadow(memory):
            with memory.store._conn as db:
                db.execute("""CREATE TABLE IF NOT EXISTS fixture_event_receipts
                    (event TEXT PRIMARY KEY, digest BLOB NOT NULL, memory TEXT NOT NULL)""")
            ordinary = memory.remember

            def remember(statement, kind, source, project, date, author, *, origin, event):
                fingerprint = sha256(json.dumps([project, statement], ensure_ascii=False).encode()).digest()
                existing = db.execute("SELECT digest,memory FROM fixture_event_receipts WHERE event=?",
                                      (event,)).fetchone()
                if existing:
                    assert existing["digest"] == fingerprint  # The fixture only retries original payloads here.
                    return f"Already remembered as {existing['memory']}."
                answer = ordinary(statement, kind, source, project, date, author, origin=origin, event=event)
                rid, duplicate = remote_device_api._saved(answer)
                assert rid and not duplicate
                if interrupt:
                    raise OSError("fixture: before replacing seal")
                with db:
                    db.execute("INSERT INTO fixture_event_receipts VALUES (?,?,?)", (event, fingerprint, rid))
                return answer

            memory.remember = remember
            return action(memory)

        return sealed.use("ana", key, shadow, writes=writes)

    def send(payload, client, *, interrupt=False):
        return remote_device_api.handle(
            folder=folder, key=key, account="ana", client_id=client, device=client,
            scopes=scope_of().split(), raw=json.dumps(payload).encode(),
            lang="es", pace=Pace(), now=NOW.timestamp(),
            use=lambda action, writes=True: admit(action, writes, interrupt=interrupt),
        )

    def read():
        def gather(memory):
            [row] = memory._active()
            keys = {x[0] for x in memory.store._conn.execute("SELECT event FROM fixture_event_receipts")}
            return row.metadata.get("reinforcement_count", 0), keys
        return SealedMemories(accounts).use("ana", key, gather, writes=False)

    code, first, _ = send(a, "c1")
    assert code == 200 and first["saved"]
    key_a = remote_device_api._digest("c1", a["event_id"])
    key_b = remote_device_api._digest("c2", b["event_id"])
    assert read() == (0, {key_a})
    with pytest.raises(OSError, match="before replacing seal"):
        send(b, "c2", interrupt=True)
    assert read() == (0, {key_a})

    with patch.object(remote_device_api, "_write", side_effect=OSError("fixture: missing delivery receipt")):
        with pytest.raises(OSError, match="missing delivery receipt"):
            send(b, "c2")
    assert read() == (1, {key_a, key_b})  # A fresh reader can see both or neither new changes.
    assert len(remote_device_api.read(folder, key, "ana")["seen"]) == 1
    assert send(b, "c2") == (200, {"saved": True, "duplicate": True, "memory_id": first["memory_id"]}, 0)
    assert read() == (1, {key_a, key_b})

    # This fixture is NOT a complete design. A receipt must not say saved when
    # what it points at has subsequently been deliberately forgotten.
    old_id = first["memory_id"]
    sealed.use("ana", key, lambda memory: memory.forget([old_id]), writes=True)
    reopened = SealedMemories(accounts)
    assert reopened.use("ana", key, lambda memory: memory.store.get(old_id), writes=False) is None
    assert send(b, "c2") == (200, {"saved": True, "duplicate": True, "memory_id": old_id}, 0)
    remote_device_api._write(folder, key, "ana", {"devices": {}, "seen": {}})
    # Removing the outer cache is not sufficient with a same-seal receipt.
    assert send(b, "c2") == (200, {"saved": True, "duplicate": True, "memory_id": old_id}, 0)
    assert reopened.use("ana", key, lambda memory: memory.store.get(old_id), writes=False) is None
    remaining_receipts = reopened.use(
        "ana", key,
        lambda memory: tuple(tuple(r) for r in memory.store._conn.execute(
            "SELECT event,memory FROM fixture_event_receipts ORDER BY event"
        )),
        writes=False,
    )
    assert set(remaining_receipts) == {(key_a, old_id), (key_b, old_id)}
