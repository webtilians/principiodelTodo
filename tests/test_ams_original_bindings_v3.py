import pytest

from observatory.ams_original_bindings import Original, OriginalBindings, Scope, VerifiedLineage, review_restored
from src.infinito3.remote import SealedMemories
from src.infinito3.remote_accounts import Accounts
from src.infinito3.remote_backup import backup, restore
from src.infinito3.remote_device_api import FILE as DEVICE_REGISTRY

SCOPE = Scope("ams-fixture", "aurora")
OTHER = Scope("ams-fixture", "boreal")
A, B = Original(SCOPE, "source-a-revision-1", "visit-a"), Original(SCOPE, "source-b-revision-1", "visit-a")
FOREIGN = Original(OTHER, A.revision_id, A.note_id)
TEXT = "Una nota de prueba conserva los acentos.".encode()
KEY = b"temporary lab key only"


@pytest.fixture(params=[False, True], ids=["full-index", "compact-index"])
def store(request):
    db = OriginalBindings(KEY, compact=request.param)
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
@pytest.mark.parametrize("separate_note", [False, True])
def test_actual_sealed_restore_without_delivery_registry(store, tmp_path, forgotten, separate_note):
    pytest.importorskip("cryptography")
    assert store.bind(A, TEXT) and store.bind(B, TEXT)
    different = Original(SCOPE, "source-c-revision-1", "visit-b")
    if separate_note:
        assert store.bind(different, TEXT)
    expected = ((int(separate_note), int(separate_note), 3) if forgotten else (1, 2 + separate_note, 0))
    if forgotten:
        assert store.forget_note(A)
        assert counts(store) == expected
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
        assert counts(reopened) == expected
        if separate_note:
            assert reopened.read(SCOPE, different.revision_id, allowed=frozenset({different})) == TEXT
        for source in (A, B):
            assert reopened.read(SCOPE, source.revision_id, allowed=frozenset({source})) == (None if forgotten else TEXT)
        if forgotten:
            assert not reopened.bind(A, TEXT) and not reopened.bind(B, TEXT)
            renamed = Original(SCOPE, "fresh-revision-id", A.note_id)
            assert not reopened.bind(renamed, TEXT)
            assert counts(reopened) == expected
    finally:
        reopened.close()


def test_forgetting_one_project_does_not_remove_other_project_binding(store):
    assert store.bind(A, TEXT) and store.bind(B, TEXT) and store.bind(FOREIGN, TEXT)
    assert store.forget_note(A)
    assert counts(store) == (1, 1, 3)
    assert store.read(OTHER, FOREIGN.revision_id, allowed=frozenset({FOREIGN})) == TEXT
    assert store.read(SCOPE, A.revision_id, allowed=frozenset({A})) is None


def test_old_backup_is_not_current_and_newer_forget_marks_hide_its_exact_originals(store):
    assert store.bind(A, TEXT) and store.bind(B, TEXT) and store.bind(FOREIGN, TEXT)
    later_visit = Original(SCOPE, "source-c-revision-1", "visit-b")
    assert store.bind(later_visit, TEXT)
    older = OriginalBindings(KEY, store.snapshot())
    try:
        # Positive witness: a pre-forget copy really retains readable old bytes.
        assert older.read(SCOPE, A.revision_id, allowed=frozenset({A})) == TEXT
        assert store.forget_note(A)
        live_before, backup_before = store.snapshot(), older.snapshot()
        for source in (A, B):
            result = review_restored(older, source, allowed=frozenset({source}),
                                     current=store, lineage=VerifiedLineage(SCOPE, 1, 2))
            assert result.status == "forgotten" and result.content is None
        result = review_restored(older, FOREIGN, allowed=frozenset({FOREIGN}),
                                 current=store, lineage=VerifiedLineage(OTHER, 1, 2))
        assert result.status == "restored_only" and result.content == TEXT
        same_project = review_restored(older, later_visit, allowed=frozenset({later_visit}),
                                       current=store, lineage=VerifiedLineage(SCOPE, 1, 2))
        assert same_project.status == "restored_only" and same_project.content == TEXT
        assert store.snapshot() == live_before and older.snapshot() == backup_before
    finally:
        older.close()


@pytest.mark.parametrize("lineage", [None, VerifiedLineage(SCOPE, 2, 2), VerifiedLineage(SCOPE, 2, 1),
                                     VerifiedLineage(OTHER, 1, 2)])
def test_unproven_lineage_exposes_no_text(store, lineage):
    assert store.bind(A, TEXT)
    restored = OriginalBindings(KEY, store.snapshot())
    try:
        result = review_restored(restored, A, allowed=frozenset({A}), current=store, lineage=lineage)
        assert result.status == "unverified" and result.content is None
    finally:
        restored.close()


def test_no_live_ledger_wrong_key_and_denied_scope_hide_all_content(store):
    assert store.bind(A, TEXT)
    other_ledger = OriginalBindings(b"separate fixture only")
    try:
        lineage = VerifiedLineage(SCOPE, 1, 2)
        for ledger in (None, other_ledger):
            result = review_restored(store, A, allowed=frozenset({A}), current=ledger, lineage=lineage)
            assert result.status == "unverified" and result.content is None
        closed = review_restored(store, A, allowed=frozenset(), current=store, lineage=lineage)
        assert closed.status == "unavailable" and closed.content is None
    finally:
        other_ledger.close()


def test_changed_logical_note_id_is_not_permission_to_read_rebind_or_forget(store):
    assert store.bind(A, TEXT)
    wrong = Original(SCOPE, A.revision_id, "other-visit")
    assert not store.bind(wrong, TEXT)
    assert not store.forget_note(wrong)
    assert store.read(SCOPE, A.revision_id, allowed=frozenset({wrong})) is None
    assert store.read(SCOPE, A.revision_id, allowed=frozenset({A})) == TEXT


def test_unversioned_experimental_image_is_not_migrated(store):
    store.db.execute("PRAGMA user_version=0")
    with pytest.raises(ValueError, match="no automatic migration"):
        OriginalBindings(KEY, store.snapshot())


def test_fingerprint_collision_is_not_accepted_as_exact_text(monkeypatch):
    monkeypatch.setattr(OriginalBindings, "_fingerprint", staticmethod(lambda _: bytes(32)))
    db = OriginalBindings(KEY, compact=True)
    try:
        separate = Original(SCOPE, "source-c", "visit-b")
        other = TEXT[:-1] + b"!"
        assert db.bind(A, TEXT) and db.bind(B, TEXT) and db.bind(separate, other)
        assert counts(db) == (2, 3, 0)
        assert db.read(SCOPE, separate.revision_id, allowed=frozenset({separate})) == other
        assert db.read(SCOPE, A.revision_id, allowed=frozenset({A})) == TEXT
        assert db.forget_note(A)
        assert db.read(SCOPE, separate.revision_id, allowed=frozenset({separate})) == other
    finally:
        db.close()


def test_failed_original_insert_rolls_back_payload_and_retry_is_idempotent(store):
    import sqlite3

    store.db.execute("""CREATE TEMP TRIGGER fail_binding BEFORE INSERT ON originals
                         BEGIN SELECT RAISE(ABORT, 'fixture interrupted binding'); END;""")
    with pytest.raises(sqlite3.IntegrityError, match="fixture interrupted binding"):
        store.bind(A, TEXT)
    assert counts(store) == (0, 0, 0)
    store.db.execute("DROP TRIGGER fail_binding")
    assert store.bind(A, TEXT)
    assert store.bind(A, TEXT)
    assert counts(store) == (1, 1, 0)


def test_failed_note_delete_does_not_commit_suppression_marks(store):
    import sqlite3

    assert store.bind(A, TEXT) and store.bind(B, TEXT)
    store.db.execute("""CREATE TEMP TRIGGER fail_delete BEFORE DELETE ON originals
                         BEGIN SELECT RAISE(ABORT, 'fixture interrupted deletion'); END;""")
    with pytest.raises(sqlite3.IntegrityError, match="fixture interrupted deletion"):
        store.forget_note(A)
    assert counts(store) == (1, 2, 0)
    assert store.read(SCOPE, A.revision_id, allowed=frozenset({A})) == TEXT
    store.db.execute("DROP TRIGGER fail_delete")
    assert store.forget_note(A)
    assert counts(store) == (0, 0, 3)


@pytest.mark.parametrize("cut", ["before-replace", "after-replace"])
def test_sealed_write_interruption_reopens_either_old_or_committed_image(store, tmp_path, monkeypatch, cut):
    from pathlib import Path

    pytest.importorskip("cryptography")
    accounts = Accounts(tmp_path)
    key, _ = accounts.create(SCOPE.account, "fixture only isolated write interruption")
    sealed = SealedMemories(accounts)
    assert store.bind(A, TEXT)
    sealed.write(SCOPE.account, key, store.snapshot())
    assert store.bind(B, TEXT)
    replace = Path.replace

    def interrupt(source, target):
        if cut == "after-replace":
            replace(source, target)
        raise OSError("fixture: result not confirmed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="result not confirmed"):
            sealed.write(SCOPE.account, key, store.snapshot())
    before_retry = OriginalBindings(KEY, sealed.read(SCOPE.account, key))
    try:
        assert counts(before_retry) == (1, 1 if cut == "before-replace" else 2, 0)
        assert before_retry.read(SCOPE, A.revision_id, allowed=frozenset({A})) == TEXT
        assert before_retry.bind(B, TEXT)
        sealed.write(SCOPE.account, key, before_retry.snapshot())
    finally:
        before_retry.close()
    recovered = OriginalBindings(KEY, sealed.read(SCOPE.account, key))
    try:
        assert counts(recovered) == (1, 2, 0)
        assert recovered.read(SCOPE, B.revision_id, allowed=frozenset({B})) == TEXT
    finally:
        recovered.close()


def test_admission_receipts_require_active_exact_binding_after_forget_and_reopen(store):
    from observatory.ams_note_event_shadow import Admission, admit_note

    key_a, key_b = "a" * 32, "b" * 32
    first = admit_note(store, SCOPE, key_a, TEXT)
    other = admit_note(store, SCOPE, key_b, TEXT)
    assert first.status == other.status == "stored" and first.original != other.original
    assert admit_note(store, SCOPE, key_a, TEXT) == Admission("duplicate", first.original)
    assert admit_note(store, SCOPE, key_a, TEXT + b"!") == Admission("unavailable")
    assert store.forget_note(first.original)
    restored = OriginalBindings(KEY, store.snapshot())
    try:
        # This is the current post-forget image reopened, not an earlier backup.
        assert admit_note(restored, SCOPE, key_a, TEXT) == Admission("unavailable")
        assert admit_note(restored, SCOPE, key_a, TEXT + b"!") == Admission("unavailable")
        assert admit_note(restored, SCOPE, key_b, TEXT) == Admission("duplicate", other.original)
        assert counts(restored) == (1, 1, 2)
    finally:
        restored.close()


def test_explicit_backup_opening_does_not_issue_receipts_or_grant_current_status(store):
    import sqlite3
    from hashlib import sha256
    from observatory.ams_original_bindings import VerifiedImageLineage

    assert store.bind(A, TEXT)
    unrelated = Original(SCOPE, "source-z", "visit-z")
    assert store.bind(unrelated, TEXT)
    image = store.snapshot()
    assert store.forget_note(A)
    historical = OriginalBindings.open_backup(KEY, image)
    try:
        before = historical.snapshot()
        all_grants = frozenset({A, unrelated})
        assert historical.read(SCOPE, A.revision_id, allowed=all_grants) is None
        assert historical.admit(A, TEXT) == historical.admit(unrelated, TEXT) == "unavailable"
        assert not historical.forget_note(A)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            historical.db.execute("DELETE FROM originals")
        lineage = VerifiedImageLineage(SCOPE, 1, 2, sha256(image).digest(), sha256(store.snapshot()).digest())
        assert review_restored(historical, A, allowed=all_grants, current=historical, lineage=lineage).status == "unverified"
        assert review_restored(historical, A, allowed=all_grants, current=store, lineage=lineage).status == "forgotten"
        known = review_restored(historical, unrelated, allowed=all_grants, current=store, lineage=lineage)
        assert known.status == "restored_only" and known.content == TEXT
        assert historical.snapshot() == before
    finally:
        historical.close()


def test_historical_read_rejects_replaced_backup_or_stale_current_image(store):
    from hashlib import sha256
    from observatory.ams_original_bindings import VerifiedImageLineage

    allowed = frozenset({A, B})
    assert store.bind(A, TEXT) and store.bind(B, TEXT)
    backup = store.snapshot()
    stale = OriginalBindings(KEY, backup)
    different = Original(SCOPE, "source-z", "visit-z")
    assert store.bind(different, TEXT)
    other_backup = OriginalBindings.open_backup(KEY, store.snapshot())
    authentic = OriginalBindings.open_backup(KEY, backup)
    assert store.forget_note(A)
    proof = VerifiedImageLineage(SCOPE, 1, 3, sha256(backup).digest(), sha256(store.snapshot()).digest())
    try:
        # A and B have the same logical occurrence here, so both are hidden in the authentic backup.
        assert review_restored(authentic, A, allowed=allowed, current=store, lineage=proof).status == "forgotten"
        for candidate, live, attest in (
            (other_backup, store, proof),
            (authentic, stale, proof),
            (authentic, store, VerifiedLineage(SCOPE, 1, 3)),
        ):
            result = review_restored(candidate, A, allowed=allowed, current=live, lineage=attest)
            assert result.status == "unverified" and result.content is None
    finally:
        for db in (stale, other_backup, authentic):
            db.close()


def test_historical_batch_preserves_per_original_status_and_checks_image_once(store, monkeypatch):
    from hashlib import sha256
    from observatory.ams_original_bindings import VerifiedImageLineage, review_restored_batch

    originals = tuple(Original(SCOPE, f"id-{i}", f"note-{i}") for i in range(12))
    assert all(store.bind(orig, TEXT) for orig in originals)
    backup = store.snapshot()
    assert store.forget_note(originals[0])
    proof = VerifiedImageLineage(SCOPE, 1, 2, sha256(backup).digest(), sha256(store.snapshot()).digest())
    allowed = frozenset(originals[:-1])
    history = OriginalBindings.open_backup(KEY, backup)
    calls = 0
    snapshot = store.snapshot

    def counted():
        nonlocal calls
        calls += 1
        return snapshot()

    monkeypatch.setattr(store, "snapshot", counted)
    try:
        separate = tuple(review_restored(history, o, allowed=allowed, current=store, lineage=proof)
                         for o in originals)
        assert calls == 11
        calls = 0
        batch = review_restored_batch(history, originals, allowed=allowed, current=store, lineage=proof)
        assert batch == separate
        assert calls == 1
        assert (batch[0].status, batch[0].content) == ("forgotten", None)
        assert all(r.status == "restored_only" and r.content == TEXT for r in batch[1:-1])
        assert (batch[-1].status, batch[-1].content) == ("unavailable", None)
        # Reuse is per call; a changed current checkpoint must invalidate the entire eligible batch.
        assert store.forget_note(originals[1])
        assert {r.status for r in review_restored_batch(history, originals, allowed=allowed,
                                                       current=store, lineage=proof)} == {"unverified", "unavailable"}
    finally:
        history.close()
