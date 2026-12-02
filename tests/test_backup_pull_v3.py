"""The Windows task that brings the server's copies to the PC (remote/deploy/windows/infinito-backup-pull.ps1).

Until 02/12/2026, in Windows PowerShell 5.1, a copy the checker refused stayed as .part and the task ended with 0,
because a line on the checker's stderr cut the script before it read the exit code. Here the script runs in the real
powershell.exe with stand-ins for ssh, scp, the checker and the on-screen warning, so nothing reaches a server and no
message pops up. Only on Windows.
"""
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "remote" / "deploy" / "windows" / "infinito-backup-pull.ps1"
POWERSHELL = shutil.which("powershell.exe")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="Windows PowerShell runs only on Windows")

FAKES = {
    # The server's folder of copies: the names in FAKE_NAMES, or no answer at all.
    "ssh": """
import os, sys
if os.environ.get("FAKE_SSH_FAIL"):
    sys.stderr.write("ssh: connect to host 10.0.0.1 port 22: Connection timed out\\n")
    sys.exit(255)
sys.stdout.write(open(os.environ["FAKE_NAMES"], encoding="utf-8").read())
""",
    # scp -q <options> server:/folder/<name> <target>: the copy comes from FAKE_SOURCE.
    "scp": """
import os, shutil, sys
source, target = sys.argv[-2], sys.argv[-1]
name = source.rsplit("/", 1)[-1]
path = os.path.join(os.environ["FAKE_SOURCE"], name)
if not os.path.exists(path):
    sys.stderr.write("scp: " + name + ": No such file or directory\\n")
    sys.exit(1)
shutil.copyfile(path, target)
""",
    # infinito-remote verify-backup <file>: refuses a copy that says it is damaged, on stderr, as the real one does.
    "checker": """
import sys
if b"damaged" in open(sys.argv[2], "rb").read():
    sys.stderr.write("unexpected entry memories/ana/photos/x.sealed\\n")
    sys.exit(1)
print("ok")
""",
    # msg.exe <user> <text>: written down instead of shown.
    "notify": """
import os, sys
open(os.environ["FAKE_NOTIFIED"], "a", encoding="utf-8").write(" | ".join(sys.argv[1:]) + "\\n")
""",
}


def name_at(moment: datetime) -> str:
    return f"infinito-{moment:%Y%m%d-%H%M%S}.tar.gz"


NOW = datetime.now(timezone.utc).replace(microsecond=0)
FRESH, FRESHER = name_at(NOW - timedelta(hours=2)), name_at(NOW - timedelta(hours=1))
OLD = name_at(NOW - timedelta(days=10))


class Place:
    """A PC with its folder of copies, a server's folder and the stand-ins, all in tmp_path."""

    def __init__(self, tmp_path: Path):
        self.root, self.folder, self.source = tmp_path, tmp_path / "copias", tmp_path / "server"
        self.folder.mkdir()
        self.source.mkdir()
        self.names, self.notified = tmp_path / "names.txt", tmp_path / "notified.txt"
        self.names.write_text("", encoding="utf-8")
        self.programs = {}
        for name, code in FAKES.items():
            script = tmp_path / f"fake_{name}.py"
            script.write_text(code, encoding="utf-8")
            wrapper = tmp_path / f"fake_{name}.cmd"
            wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\nexit /b %ERRORLEVEL%\r\n',
                               encoding="ascii")
            self.programs[name] = wrapper

    def server_has(self, **copies: bytes) -> None:
        for name, content in copies.items():
            (self.source / name).write_bytes(content)
        self.names.write_text("\n".join(sorted(copies)) + "\n", encoding="utf-8")

    def run(self, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT),
             "-Server", "root@10.0.0.1", "-Key", str(self.root / "no-key"), "-Folder", str(self.folder),
             "-Checker", str(self.programs["checker"]), "-Ssh", str(self.programs["ssh"]),
             "-Scp", str(self.programs["scp"]), "-Notify", str(self.programs["notify"])],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "FAKE_NAMES": str(self.names), "FAKE_SOURCE": str(self.source),
                 "FAKE_NOTIFIED": str(self.notified), **env})

    def files(self):
        return sorted(path.name for path in self.folder.iterdir() if path.name != "pull.log")

    def last_log(self) -> str:
        return (self.folder / "pull.log").read_text(encoding="utf-8-sig").strip().splitlines()[-1]

    def was_notified(self) -> bool:
        return self.notified.exists() and bool(self.notified.read_text(encoding="utf-8").strip())


def test_a_copy_the_checker_refuses_is_deleted_and_the_task_says_it_failed(tmp_path):
    place = Place(tmp_path)
    (place.folder / (OLD + ".part")).write_bytes(b"half a copy from a run cut short")
    damaged = name_at(NOW - timedelta(minutes=30))
    place.server_has(**{FRESH: b"good copy", damaged: b"damaged copy"})
    done = place.run()
    assert done.returncode == 1, done.stdout + done.stderr
    assert place.files() == [FRESH]  # the good one kept, the damaged one and every .part gone
    line = place.last_log()
    assert "FAILED:" in line and f"{damaged} came damaged" in line
    assert "unexpected entry memories/ana/photos/x.sealed" in line  # the checker's own reason, for the PC's panel
    assert not place.was_notified()  # the newest good copy is two hours old: nothing to warn about


def test_every_copy_that_comes_and_passes_is_kept_and_the_task_ends_well(tmp_path):
    place = Place(tmp_path)
    place.server_has(**{FRESH: b"good", FRESHER: b"good too", "not-a-copy.txt": b"ignored"})
    done = place.run()
    assert done.returncode == 0, done.stdout + done.stderr
    assert place.files() == [FRESH, FRESHER] and place.last_log().endswith("ok: 2 new, 2 kept")
    again = place.run()  # nothing new: still well
    assert again.returncode == 0 and place.last_log().endswith("ok: 0 new, 2 kept")


def test_a_server_that_does_not_answer_or_a_copy_that_does_not_come_is_a_failure(tmp_path):
    place = Place(tmp_path)
    place.server_has(**{FRESH: b"good"})
    done = place.run(FAKE_SSH_FAIL="1")
    assert done.returncode == 1
    assert "FAILED: the server did not answer (ssh: connect to host 10.0.0.1 port 22: Connection timed out)" in \
        (place.folder / "pull.log").read_text(encoding="utf-8-sig")
    assert place.was_notified()  # and with no copy at all on this PC, the person is told on screen
    (place.source / FRESH).unlink()  # listed, but it does not come
    done = place.run()
    run = (place.folder / "pull.log").read_text(encoding="utf-8-sig").strip().splitlines()[-2:]
    assert done.returncode == 1 and f"FAILED: could not bring {FRESH}" in run[0]  # then the warning: no copy yet
    assert place.files() == []  # no .part left behind


def test_a_run_that_works_but_finds_only_an_old_copy_warns_and_says_so(tmp_path):
    place = Place(tmp_path)
    place.server_has(**{OLD: b"good but old"})
    done = place.run()
    assert done.returncode == 2, done.stdout + done.stderr
    assert place.files() == [OLD] and "tiene mas de 3 dias" in place.last_log()
    notified = place.notified.read_text(encoding="utf-8")
    assert os.environ.get("USERNAME", "") in notified and "copia de seguridad mas reciente" in notified


def test_the_script_is_plain_ascii_so_windows_powershell_reads_it_as_written():
    """Windows PowerShell 5.1 reads a .ps1 without a BOM as ANSI: anything past ASCII would change on the way."""
    assert all(byte < 128 for byte in SCRIPT.read_bytes())
