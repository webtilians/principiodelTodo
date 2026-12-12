"""Cross-process test of generation publication, without a running service."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

IDS = {"old": ["old-a", "old-b"], "new": ["new-a", "new-b"]}


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def synced_file(path, data):
    with path.open("w", encoding="ascii") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def receipt(root, generation):
    pending = root / ".receipt"
    synced_file(pending, generation)
    pending.replace(root / "receipt")
    fsync_directory(root)


def setup(root):
    for generation, ids in IDS.items():
        synced_file(root / (generation + ".json"), json.dumps(ids))
    synced_file(root / "current", "old")
    receipt(root, "old")


def exact(root, generation):
    if generation not in IDS:
        return False
    try:
        return json.loads((root / (generation + ".json")).read_text(encoding="ascii")) == IDS[generation]
    except (OSError, ValueError):
        return False


def publish(root, phase):
    assert exact(root, "new")
    pending = root / ".pointer"
    with pending.open("w", encoding="ascii") as handle:
        handle.write("new")
        handle.flush()
        if phase == "before_pointer_fsync":
            os._exit(79)
        os.fsync(handle.fileno())
    if phase == "before_swap":
        os._exit(79)
    pending.replace(root / "current")
    if phase == "after_swap":
        os._exit(79)
    if phase == "directory_fsync_error":
        # The pointer is visible, but the write has not been acknowledged.
        raise OSError(errno.EIO, "simulated publication directory fsync error")
    fsync_directory(root)
    receipt(root, "new")


def read(root, recover):
    generation = (root / "current").read_text(encoding="ascii")
    if not exact(root, generation):
        return {"visible": generation, "ready": False, "served": []}
    ready = generation == (root / "receipt").read_text(encoding="ascii")
    if not ready and recover:
        fsync_directory(root)
        receipt(root, generation)
        ready = True
    return {"visible": generation, "ready": ready, "served": IDS[generation] if ready else []}


def child(root, command, argument):
    return subprocess.run([sys.executable, __file__, str(root), command, argument],
                          capture_output=True, text=True, timeout=15, check=False)


def reader(root, reconcile=False):
    result = child(root, "read", "recover" if reconcile else "normal")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="POSIX directory fsync")
@pytest.mark.parametrize("phase", ["before_pointer_fsync", "before_swap", "after_swap", "directory_fsync_error"])
def test_failed_publication_from_a_fresh_process(tmp_path, phase):
    setup(tmp_path)
    writer = child(tmp_path, "write", phase)
    assert writer.returncode == (78 if phase == "directory_fsync_error" else 79), writer.stderr
    assert (tmp_path / "receipt").read_text(encoding="ascii") == "old"
    before = reader(tmp_path)
    after = reader(tmp_path, reconcile=True)
    visible = "old" if phase.startswith("before") else "new"
    assert before == {"visible": visible, "ready": visible == "old",
                      "served": IDS["old"] if visible == "old" else []}
    assert after == {"visible": visible, "ready": True, "served": IDS[visible]}


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="POSIX directory fsync")
def test_unverifiable_visible_generation_stays_stopped(tmp_path):
    setup(tmp_path)
    assert child(tmp_path, "write", "after_swap").returncode == 79
    synced_file(tmp_path / "new.json", json.dumps(["new-a"]))
    assert reader(tmp_path, reconcile=True) == {"visible": "new", "ready": False, "served": []}
    assert (tmp_path / "receipt").read_text(encoding="ascii") == "old"


if __name__ == "__main__":
    root, command, argument = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if command == "write":
        try:
            publish(root, argument)
        except OSError as exc:
            if exc.errno != errno.EIO or argument != "directory_fsync_error":
                raise
            sys.exit(78)
    else:
        print(json.dumps(read(root, argument == "recover")))
