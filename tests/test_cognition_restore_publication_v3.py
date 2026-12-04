"""Evaluate the restore publication point with synthetic local sealed data."""
from contextlib import closing
from datetime import datetime, timezone
import errno
from pathlib import Path
import secrets
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.infinito3 import remote_backup


class Fixture:
    def __init__(self, base):
        pytest.importorskip("cryptography")
        from src.infinito3.remote import SealedMemories

        self.cls = SealedMemories
        self.key = secrets.token_bytes(32)  # Fixture only, no account credential.
        self.base = base
        self.old = base / "old"
        self.pointer = base / "current"
        self.pointer.write_text(self.old.name, encoding="ascii")
        newer = base / "backup-source"
        for root, name in ((self.old, "old"), (newer, "new")):
            for owner in ("alpha", "beta"):
                self.put(root, owner, f"{name}-{owner}")
        copies = base / "copies"
        remote_backup.backup(newer, copies)
        self.archive = next(copies.glob("*.tar.gz"))

    def sealed(self, root):
        return self.cls(SimpleNamespace(memory_folder=lambda n: root / "people" / n))

    def put(self, root, owner, key):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE TABLE evidence (id TEXT)")
            conn.execute("INSERT INTO evidence VALUES (?)", (key,))
            conn.commit()
            self.sealed(root).write(owner, self.key, conn.serialize())

    def visible(self, root):
        ids = []
        for owner in ("alpha", "beta"):
            blob = self.sealed(root).read(owner, self.key)
            if blob is not None:
                with closing(sqlite3.connect(":memory:")) as conn:
                    conn.deserialize(blob)
                    ids.extend(row[0] for row in conn.execute("SELECT id FROM evidence"))
        return tuple(ids)

    def serve(self):
        return self.visible(self.base / self.pointer.read_text(encoding="ascii"))

    def prepare_and_publish(self, stage):
        remote_backup.restore(self.archive, stage)
        if self.visible(stage) != ("new-alpha", "new-beta"):
            raise ValueError("unverified restore")
        pending = self.base / f".publish-{uuid4().hex}"
        pending.write_text(stage.name, encoding="ascii")
        pending.replace(self.pointer)  # Test seam; does not implement a durable deploy.


def fail_write(monkeypatch, root, fail_after):
    original = Path.write_bytes
    accepted = []

    def simulated(path, data):
        if path.is_relative_to(root) and path.name == "memory.sealed":
            if len(accepted) == fail_after:
                raise OSError(errno.ENOSPC, "simulated offline write failure")
            accepted.append(path)
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", simulated)


@pytest.mark.parametrize("fail_after", [0, 1])
def test_direct_vs_staged_on_synchronous_io_error(tmp_path, monkeypatch, fail_after):
    control_dir, candidate_dir = tmp_path / "direct", tmp_path / "staged"
    control_dir.mkdir()
    candidate_dir.mkdir()
    direct, staged = Fixture(control_dir), Fixture(candidate_dir)
    with monkeypatch.context() as patch:
        fail_write(patch, direct.old, fail_after)
        with pytest.raises(OSError) as exc:
            remote_backup.restore(direct.archive, direct.old)
        assert exc.value.errno == errno.ENOSPC
    assert direct.serve() == ("new-alpha",)[:fail_after]
    aside = next(direct.old.glob("before-restore-*"))
    assert direct.visible(aside) == ("old-alpha", "old-beta")
    stage = staged.base / "generation-attempt"
    with monkeypatch.context() as patch:
        fail_write(patch, stage, fail_after)
        with pytest.raises(OSError) as exc:
            staged.prepare_and_publish(stage)
        assert exc.value.errno == errno.ENOSPC
    assert staged.serve() == ("old-alpha", "old-beta")
    staged.prepare_and_publish(staged.base / "generation-success")
    assert staged.serve() == ("new-alpha", "new-beta")


def test_same_second_direct_rollback_directories_are_not_distinct(tmp_path, monkeypatch):
    example = Fixture(tmp_path)
    fixed = datetime(2026, 12, 4, tzinfo=timezone.utc)
    monkeypatch.setattr(remote_backup, "datetime", SimpleNamespace(now=lambda tz: fixed))
    remote_backup.restore(example.archive, example.old)
    remote_backup.restore(example.archive, example.old)
    copies = list(example.old.glob("before-restore-*"))
    assert len(copies) == 1
    assert example.visible(copies[0]) == ("old-alpha", "old-beta")
    assert (copies[0] / "people" / "people" / "alpha" / "memory.sealed").is_file()
