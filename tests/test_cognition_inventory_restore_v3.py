"""Exercise actual backup and sealed images on temporary synthetic data only."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.infinito3 import remote_backup


class Case:
    def __init__(self, base):
        pytest.importorskip("cryptography")
        from src.infinito3.remote import SealedMemories

        self.root = base / "remote"
        self.copies = base / "copies"
        self.checkpoint = base / "desktop_checkpoint"
        self.identity = base / "test_generation"  # Test seam; not a production marker.
        self.store = SealedMemories(SimpleNamespace(
            memory_folder=lambda name: self.root / "people" / name))
        self.name = "synthetic"
        self.key = bytes(range(32))  # Not an account or runtime credential.
        self.generation = uuid4().hex
        self.identity.write_text(self.generation, encoding="ascii")
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE TABLE inventory (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                         "id TEXT NOT NULL, active INTEGER NOT NULL)")
            conn.commit()
            self.store.write(self.name, self.key, conn.serialize())

    def edit(self, *rows):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.deserialize(self.store.read(self.name, self.key))
            conn.executemany("INSERT INTO inventory (id,active) VALUES (?,?)", rows)
            conn.commit()
            self.store.write(self.name, self.key, conn.serialize())

    def snapshot(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.deserialize(self.store.read(self.name, self.key))
            high = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='inventory'").fetchone()[0]
            active = conn.execute("SELECT seq,id FROM inventory WHERE active=1 ORDER BY seq").fetchall()
            return high, active

    def backup(self):
        remote_backup.backup(self.root, self.copies)
        return next(self.copies.glob("*.tar.gz"))

    def restore(self, archive):
        remote_backup.restore(archive, self.root)
        # Simulate the intended invalidation signal after the real restore.
        self.generation = uuid4().hex
        self.identity.write_text(self.generation, encoding="ascii")

    def page_after(self, generation, cursor):
        if generation != self.identity.read_text(encoding="ascii"):
            return "generation_changed", ()
        _, active = self.snapshot()
        return "ok", tuple(key for seq, key in active if seq > cursor)


@pytest.mark.parametrize("catch_up", [False, True])
def test_restored_memory_requires_new_generation(tmp_path, catch_up):
    demo = Case(tmp_path)
    demo.edit(("retained", 1), ("inactive", 0))
    archive = demo.backup()
    demo.edit(("post_backup_a", 1), ("post_backup_b", 1))
    old_high, _ = demo.snapshot()
    old_generation = demo.generation
    demo.checkpoint.write_text(str(old_high), encoding="ascii")
    demo.restore(archive)
    demo.edit(("after_restore", 1))
    if catch_up:
        demo.edit(("another_new", 1), ("newer_still", 1))
    cutoff = int(demo.checkpoint.read_text(encoding="ascii"))
    high, visible = demo.snapshot()
    assert cutoff == 4
    legacy = tuple(key for seq, key in visible if seq > cutoff)
    assert "after_restore" not in legacy
    assert (high >= cutoff) == catch_up
    if catch_up:
        # Even the guard "restart if high dropped" accepts this stale checkpoint.
        assert legacy == ("newer_still",)
    assert demo.page_after(old_generation, cutoff) == ("generation_changed", ())
    assert demo.page_after(demo.generation, 0) == (
        "ok", ("retained", "after_restore", "another_new", "newer_still") if catch_up
        else ("retained", "after_restore"))


def test_restoring_exact_same_archive_invalidates_again(tmp_path, monkeypatch):
    demo = Case(tmp_path)
    demo.edit(("retained", 1))
    archive = demo.backup()
    frozen = datetime(2026, 12, 4, tzinfo=timezone.utc)
    times = iter((frozen, frozen + timedelta(seconds=1)))
    # Keep these two operations distinguishable in the real restore's dated aside directory.
    monkeypatch.setattr(remote_backup, "datetime", SimpleNamespace(now=lambda tz: next(times)))
    demo.restore(archive)
    first = demo.generation
    assert demo.page_after(first, 0) == ("ok", ("retained",))
    demo.restore(archive)
    assert demo.generation != first
    assert demo.page_after(first, 0) == ("generation_changed", ())
    assert demo.page_after(demo.generation, 0) == ("ok", ("retained",))
