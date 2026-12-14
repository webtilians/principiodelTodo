import json

import pytest

from src.infinito3 import remote_file_refs as refs


def test_replacement_is_versioned_idempotent_and_does_not_cross_projects():
    data = []
    a = refs.put(data, "first", "Proyecto Á", "APK", r"C:\builds\one.apk", "PC", "v1")["reference"]
    b = refs.put(data, "second", "Proyecto A", "APK", "https://example.test/two.apk")["reference"]
    assert a["id"] != b["id"]
    assert not refs.get(data, "Proyecto", "APK")["found"]
    assert refs.get(data, "proyecto A\u0301", "apk")["reference"] == a
    assert refs.put(data, "second", "Proyecto Á", "APK", r"C:\builds\new.apk", "PC")["status"] == "revision_conflict"
    args = (data, "second", "Proyecto Á", "APK", r"C:\builds\new.apk", "PC", "v2", a["revision"])
    c = refs.put(*args)["reference"]
    assert c["id"] == a["id"] and c["revision"] != a["revision"] and c["version"] == "v2"
    assert c["verification"] == "unverified" and c["verification_reason"] == "device_not_checked"
    assert refs.put(*args) == {"status": "already_current", "reference": c}
    assert refs.forget(data, "Proyecto Á", "APK", a["revision"])["status"] == "revision_conflict"
    assert refs.forget(data, "Proyecto Á", "APK", c["revision"])["status"] == "forgotten"
    assert refs.get(data, "Proyecto A", "APK")["reference"] == b
    assert refs.put(*args)["status"] == "revision_conflict"  # a stale retry cannot recreate it


def test_local_locations_preserve_unicode_spelling_and_trailing_spaces():
    raw = "/tmp/cafe\u0301.apk "
    kept = refs.put([], "app", "Demo", "apk", raw, "PC")["reference"]
    assert kept["location"] == raw


@pytest.mark.parametrize("location,device", [
    ("relative.apk", "PC"), (r"C:\old\..\new.apk", "PC"), (r"\\share\foo.apk", "PC"),
    ("/tmp/example.apk", None), ("file:///tmp/example.apk", None),
    ("https://user:pass@example.test/build.apk", None), ("https://example.test/build.apk?token=redacted", None),
    ("https://example.test/build.apk#private", None), ("https://example.test\n/build.apk", None),
    ("https://example.test/build.apk", "PC"), ("https://example.test:xx/build.apk", None),
    ("https://example.test/password%3D%20hunter2", None),
])
def test_bad_locations_are_not_kept_or_echoed(location, device):
    data = []
    with pytest.raises(refs.Refused) as refused:
        refs.put(data, "app", "Demo", "apk", location, device)
    assert not data and location not in str(refused.value)


@pytest.fixture
def opted_in(monkeypatch, request):
    monkeypatch.setenv("INFINITO_FILE_REFS_ENABLED", "1")
    return request.getfixturevalue("server")


def test_a_second_oauth_client_finds_the_reference_without_receiving_file_contents(opted_in, tmp_path):
    import tarfile

    from src.infinito3.remote_accounts import Accounts
    from src.infinito3.remote_backup import backup, restore
    from tests.test_remote_accounts_v3 import PASSWORD, app_session

    base, _, folder = opted_in
    artifact = tmp_path / "harmless-fixture.apk"
    marker = b"unused test bytes: never sent to the server"
    artifact.write_bytes(marker)
    names = {"project": "Pruebas", "alias": "APK"}
    payload = {**names, "location": str(artifact), "device": "PC de prueba", "version": "0.1"}
    [saved], _, first = app_session(base, [("file_ref_put", payload)], mode="signup")
    [found], _, second = app_session(base, [("file_ref_get", names)])
    assert first.client.client_id != second.client.client_id
    target = json.loads(saved)["reference"]
    assert json.loads(found)["reference"] == target
    assert target["location"] == str(artifact) and target["verification"] == "unverified"
    [outside], _, _ = app_session(base, [("file_ref_get", names)], mode="signup", name="otra")
    assert json.loads(outside) == {"found": False}
    accounts = Accounts(folder)
    assert accounts.set_app_level("ana", second.client.client_id, "read")
    [visible, refused], _, _ = app_session(base, [("file_ref_get", names), ("file_ref_put", payload)], storage=second)
    assert json.loads(visible)["found"] and "only read" in refused
    assert accounts.set_app_level("ana", second.client.client_id, "add")
    deletion = {**names, "expected_revision": target["revision"]}
    [refused], _, _ = app_session(base, [("file_ref_forget", deletion)], storage=second)
    assert "not forget" in refused
    moved = artifact.with_suffix(".moved")
    artifact.rename(moved)
    [stale], _, _ = app_session(base, [("file_ref_get", names)], storage=second)
    assert json.loads(stale)["reference"]["verification"] == "unverified"
    sealed = accounts.memory_folder("ana") / refs.FILE
    assert str(artifact).encode() not in sealed.read_bytes() and marker not in sealed.read_bytes()
    copies = tmp_path / "copies"
    backup(folder, copies)
    copy = next(copies.glob("*.tar.gz"))
    with tarfile.open(copy) as archive:
        assert "accounts/ana/file-refs.sealed" in archive.getnames()
        assert marker not in archive.extractfile("accounts/ana/file-refs.sealed").read()
    restored = tmp_path / "restored"
    restore(copy, restored)
    restored_accounts = Accounts(restored)
    assert refs.get(refs.read(restored_accounts.memory_folder("ana"),
                              restored_accounts.open("ana", PASSWORD), "ana"), **names)["reference"] == target
    [deleted, absent], _, _ = app_session(base, [("file_ref_forget", deletion), ("file_ref_get", names)], storage=first)
    assert json.loads(deleted)["status"] == "forgotten" and not json.loads(absent)["found"]
    assert moved.read_bytes() == marker  # only metadata was forgotten


def test_tools_are_not_registered_without_opt_in(server):
    from tests.test_remote_accounts_v3 import app_session

    _, _, client = app_session(server[0], [], mode="signup")
    assert not {tool.name for tool in client.tools}.intersection(refs.DESCRIPTIONS)


from tests.test_remote_accounts_v3 import server  # noqa: E402,F401
