import os
import sqlite3

import pytest

from desktop.infinito_desktop import guardian


def setup_paths(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root, tmp_path / "guardian.sqlite3"


def test_incomplete_check_preserves_snapshot_and_reports_no_false_deletion(tmp_path, monkeypatch):
    root, db = setup_paths(tmp_path)
    marker = root / "earlier.txt"
    marker.write_text("text")
    first = guardian.snapshot(root, db)
    scanner = guardian.os.scandir

    def inaccessible(path):
        if path == root:
            raise PermissionError("test")
        return scanner(path)

    with monkeypatch.context() as m:
        m.setattr(guardian.os, "scandir", inaccessible)
        failed = guardian.snapshot(root, db)
    assert failed["status"] == "incomplete" and not failed["baseline_updated"]
    assert guardian.history(root, db, 20)["events"] == []
    marker.unlink()
    assert guardian.snapshot(root, db)["previous"] == first["checked_at"]
    [lost] = guardian.history(root, db, 20)["events"]
    assert lost["kind"] == "removed_observed" and lost["path"] == marker.name


def test_no_project_db_or_existing_unrelated_db_changes(tmp_path):
    root, db = setup_paths(tmp_path)
    assert guardian.snapshot(root, root / "not-created.db")["reason"] == "state_path_inside_project"
    assert not list(root.iterdir())
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE unrelated(a)")
    before = db.read_bytes()
    assert guardian.snapshot(root, db)["reason"] == "state_path_is_not_guardian"
    assert db.read_bytes() == before


def test_links_not_followed_and_history_remains_readable_while_root_missing(tmp_path):
    root, db = setup_paths(tmp_path)
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "not-ours").write_text("ignore")
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    first = guardian.snapshot(root, db)
    assert first["files"] == 0 and first["skipped"] == 1
    assert guardian.snapshot(root / "link", db)["reason"] == "root_link"
    (root / "ours").write_text("new")
    guardian.snapshot(root, db)
    root.rename(tmp_path / "disconnected")
    assert guardian.snapshot(root, db)["status"] == "incomplete"
    [event] = guardian.history(root, db, 20)["events"]
    assert event["path"] == "ours"


def test_hardlink_cannot_be_a_unique_move(tmp_path):
    root, db = setup_paths(tmp_path)
    original = root / "original"
    original.write_text("text")
    try:
        os.link(original, root / "another")
    except OSError:
        pytest.skip("hardlink creation unavailable")
    guardian.snapshot(root, db)
    original.rename(root / "renamed")
    assert guardian.snapshot(root, db)["events"] == {"created_observed": 1, "removed_observed": 1}


def test_mixed_change_is_not_called_a_move():
    old = {"old": guardian.File("id", 1, 5)}
    new = {"new": guardian.File("id", 2, 6)}
    assert guardian._diff(old, new) == [("created_observed", "new", None), ("removed_observed", "old", None)]


def test_new_link_over_a_tracked_tree_never_claims_its_contents_were_deleted(tmp_path):
    root, db = setup_paths(tmp_path)
    tracked = root / "subtree"
    tracked.mkdir()
    original = tracked / "kept.txt"
    original.write_text("unchanged")
    before = guardian.snapshot(root, db)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "not-in-scope.txt").write_text("outside")
    moved = tracked.rename(tmp_path / "parked")
    try:
        tracked.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    failed = guardian.snapshot(root, db)
    assert failed == {"status": "incomplete", "reason": "tracked_path_became_opaque", "baseline_updated": False}
    assert guardian.history(root, db, 20)["events"] == []
    tracked.unlink()
    moved.rename(tracked)
    recovered = guardian.snapshot(root, db)
    assert recovered["previous"] == before["checked_at"] and not recovered["events"]
