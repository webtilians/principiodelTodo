"""Local note handler + encrypted experimental image. Never a deployable adapter."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from observatory.ams_note_event_shadow import admit_note, bound_note
from observatory.ams_original_bindings import OriginalBindings, Scope
from tests.test_ams_device_ingest_boundary_v3 import _note
from tests.test_remote_devices_api_v3 import NOW, remote_device_api, scope_of


class NoteOnlyLab:
    def __init__(self, path, compact):
        from src.infinito3.remote_accounts import Accounts

        self.accounts = Accounts(path)
        self.key, _ = self.accounts.create("ana", "isolated temporary AMS fixture")
        self.folder = self.accounts.memory_folder("ana")
        self.compact = compact

    def seal(self):
        from src.infinito3.remote import SealedMemories

        return SealedMemories(self.accounts)

    def store(self):
        return OriginalBindings(self.key, self.seal().read("ana", self.key), compact=self.compact)

    def use(self, action, writes=True):
        assert writes
        store = self.store()

        def remember(statement, kind, source, project, date, author, *, origin, event):
            outcome = admit_note(store, Scope("ana", project), event, statement.encode())
            if outcome.original is None:
                return "Unavailable in this pilot."
            if outcome.status == "stored":
                self.seal().write("ana", self.key, store.snapshot())
            prefix = "Remembered" if outcome.status == "stored" else "Already remembered"
            return f"{prefix} as {outcome.original.revision_id}."

        try:
            # Empty legacy index only for this prospective, note-only fixture.
            # Exact duplicate resolution lives in the bound original, not the legacy index.
            return action(SimpleNamespace(store=SimpleNamespace(all=lambda: ()), remember=remember))
        finally:
            store.close()

    def send(self, note, client, *, legacy_cache=False):
        from src.infinito3.remote_devices import Pace

        assert note["capability"] == "note"
        read = remote_device_api._read

        def registry(*args):
            data = read(*args)
            # Preserve device identity, capability switches and other events.
            # The lab knows the qualified key for this single prospective note.
            data["seen"].pop(remote_device_api._digest(client, note["event_id"]), None)
            return data

        def handle():
            return remote_device_api.handle(
                folder=self.folder, key=self.key, account="ana", client_id=client, device=client,
                scopes=scope_of(["note"]).split(), raw=json.dumps(note).encode(), lang="es",
                pace=Pace(), now=NOW.timestamp(), use=self.use,
            )

        if legacy_cache:
            return handle()
        with patch.object(remote_device_api, "_read", side_effect=registry):
            return handle()


@pytest.mark.parametrize("compact", [False, True])
def test_local_pilot_rechecks_original_before_confirming_retries(tmp_path, compact):
    lab = NoteOnlyLab(tmp_path, compact)
    a = {**_note(), "event_id": "aa501016-eb14-4a73-8988-fba8ebc7a2c2"}
    b = {**a, "device_id": "test-device-002"}
    replay_in_other_project = {**a, "payload": {**a["payload"], "project": "Proyecto Boreal"}}
    scope = Scope("ana", a["payload"]["project"])
    originals = [bound_note(scope, remote_device_api._digest(c, a["event_id"])) for c in ("c1", "c2")]
    first, second = originals

    # No successful receipt before replacing the file; the old image stays absent.
    from pathlib import Path
    with patch.object(Path, "replace", side_effect=OSError("fixture: before seal replacement")):
        with pytest.raises(OSError, match="before seal replacement"):
            lab.send(a, "c1")
    assert lab.seal().read("ana", lab.key) is None
    status, saved, _ = lab.send(a, "c1")
    assert status == 200 and saved["memory_id"] == first.revision_id

    # Failure after the sealed write but before the device registry confirms.
    with patch.object(remote_device_api, "_write", side_effect=OSError("fixture: lost receipt")):
        with pytest.raises(OSError, match="lost receipt"):
            lab.send(b, "c2")
    sealed = lab.seal().read("ana", lab.key)
    assert lab.send(b, "c2") == (
        200, {"saved": True, "duplicate": True, "memory_id": second.revision_id}, 0
    )
    assert lab.seal().read("ana", lab.key) == sealed  # Retry made no replacement or reinforcement.
    assert first.revision_id != second.revision_id
    assert lab.send(replay_in_other_project, "c1")[1]["error"] == "not_saved"

    store = lab.store()
    try:
        assert store.forget_note(first)
        lab.seal().write("ana", lab.key, store.snapshot())
    finally:
        store.close()

    # With the unchanged cache in front, even the new storage returns a stale positive.
    assert lab.send(a, "c1", legacy_cache=True)[1] == {
        "saved": True, "duplicate": True, "memory_id": first.revision_id,
    }
    # The prospective lab route ignores that hint, rechecks state and never returns a forgotten ID.
    status, refused, _ = lab.send(a, "c1")
    assert status == 400 and refused["error"] == "not_saved" and "memory_id" not in refused
    assert lab.send(replay_in_other_project, "c1")[1]["error"] == "not_saved"

    current = lab.store()
    try:
        assert current.read(scope, first.revision_id, allowed=frozenset(originals)) is None
        assert current.read(scope, second.revision_id, allowed=frozenset(originals)) == a["payload"]["text"].encode()
        assert current.db.execute("SELECT COUNT(*) FROM originals").fetchone()[0] == 1
    finally:
        current.close()
