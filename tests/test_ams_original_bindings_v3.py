import pytest

from observatory.ams_original_bindings import Original, OriginalBindings, Scope
from src.infinito3.remote import SealedMemories
from src.infinito3.remote_accounts import Accounts
from src.infinito3.remote_backup import backup, restore
from src.infinito3.remote_device_api import FILE as DEVICE_REGISTRY

SCOPE = Scope("ams-fixture", "aurora")
OTHER = Scope("ams-fixture", "boreal")
A, B = Original(SCOPE, "source-a-revision-1"), Original(SCOPE, "source-b-revision-1")
FOREIGN = Original(OTHER, A.revision_id)
TEXT = "Una nota de prueba conserva los acentos.".encode()
KEY = b"temporary lab key only"


@pytest.fixture
def store():
    db = OriginalBindings(KEY)
    try:
        yield db
    finally:
        db.close()


def counts(store):
    return tuple(store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                 for table in ("bodies", "originals", "suppressed"))


def test_repeated_delivery_is_one_binding_but_two_originals_share_one_body(store):
    assert store.bind(A, TEXT) and store.bind(A, TEXT)  # two deliveries, verified as the same original
    assert counts(store) == (1, 1, 0)
    assert store.bind(B, TEXT) and counts(store) == (1, 2, 0)
    assert not store.bind(A, TEXT + b" altered")
    for original in (A, B):
        assert store.read(SCOPE, original.revision_id, allowed=frozenset({original})) == TEXT


def test_equal_text_does_not_grant_another_source_or_project(store):
    assert store.bind(A, TEXT) and store.bind(B, TEXT) and store.bind(FOREIGN, TEXT)
    assert counts(store) == (2, 3, 0)
    assert store.read(SCOPE, B.revision_id, allowed=frozenset({A})) is None
    assert store.read(OTHER, A.revision_id, allowed=frozenset({A})) is None
    assert store.read(OTHER, A.revision_id, allowed=frozenset({FOREIGN})) == TEXT


@pytest.mark.parametrize("forgotten", [False, True])
def test_actual_sealed_restore_without_delivery_registry(store, tmp_path, forgotten):
    pytest.importorskip("cryptography")
    assert store.bind(A, TEXT) and store.bind(B, TEXT)
    if forgotten:
        assert store.forget_group(A)
        assert counts(store) == (0, 0, 2)
    live = tmp_path / "live"
    accounts = Accounts(live)
    password = "temporary synthetic backup fixture only"
    key, _ = accounts.create(SCOPE.account, password)
    SealedMemories(accounts).write(SCOPE.account, key, store.snapshot())
    (accounts.memory_folder(SCOPE.account) / DEVICE_REGISTRY).write_bytes(b"temporary fixture")
    copies = tmp_path / "copies"
    backup(live, copies)
    [archive] = list(copies.iterdir())
    restored = tmp_path / "restored"
    restore(archive, restored)
    recovered = Accounts(restored)
    assert not (recovered.memory_folder(SCOPE.account) / DEVICE_REGISTRY).exists()
    restored_key = recovered.open(SCOPE.account, password)
    reopened = OriginalBindings(KEY, SealedMemories(recovered).read(SCOPE.account, restored_key))
    try:
        assert counts(reopened) == ((0, 0, 2) if forgotten else (1, 2, 0))
        for source in (A, B):
            assert reopened.read(SCOPE, source.revision_id, allowed=frozenset({source})) == (None if forgotten else TEXT)
        if forgotten:
            assert not reopened.bind(A, TEXT) and not reopened.bind(B, TEXT)
            assert counts(reopened) == (0, 0, 2)
    finally:
        reopened.close()


def test_forgetting_one_project_does_not_remove_other_project_binding(store):
    assert store.bind(A, TEXT) and store.bind(B, TEXT) and store.bind(FOREIGN, TEXT)
    assert store.forget_group(A)
    assert counts(store) == (1, 1, 2)
    assert store.read(OTHER, FOREIGN.revision_id, allowed=frozenset({FOREIGN})) == TEXT
    assert store.read(SCOPE, A.revision_id, allowed=frozenset({A})) is None
