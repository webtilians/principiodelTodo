"""INFINITO Desktop 0.5.3 (desktop/infinito_desktop/watchdog.py): when the minute's look stops, where every thread was.

On 16/12/2026 the app stayed open with its window answering while no sensor looked for an hour, and it left no trace.
The watchdog runs here on a made-up clock: when it reports and when it does not (a slow minute, a PC that slept, a stall
already reported), what the report holds and never holds, and that a full or unwritable file never breaks the app.
"""
import threading
from datetime import datetime

from desktop.infinito_desktop import app, watchdog
from desktop.infinito_desktop.watchdog import Watchdog

NOON = datetime(2026, 12, 16, 13, 18, 53)


class Clock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def dog(tmp_path, clock):
    return Watchdog(tmp_path, clock=clock, now=lambda: NOON)


def run_checks(guard, clock, seconds, every=watchdog.CHECK_SECONDS):
    """The watchdog thread's checks over some seconds, without a thread: what each check said."""
    said = []
    for _ in range(int(seconds // every)):
        clock.advance(every)
        said.append(guard.check())
    return said


def test_a_look_that_keeps_running_is_never_reported(tmp_path):
    clock = Clock()
    guard = dog(tmp_path, clock)
    for _ in range(30):  # half an hour of minutes, each one beating
        assert not any(run_checks(guard, clock, 60))
        guard.beat()
    assert not (tmp_path / watchdog.FILE).exists()


def test_a_slow_minute_is_not_a_stall(tmp_path):
    """A notification that takes 30 seconds, a busy PC: the look comes late, but within three minutes."""
    clock = Clock()
    guard = dog(tmp_path, clock)
    assert not any(run_checks(guard, clock, 150))
    guard.beat()
    assert not any(run_checks(guard, clock, 150))
    assert not (tmp_path / watchdog.FILE).exists()


def test_a_stall_is_reported_once_with_every_thread_and_its_end_in_one_line(tmp_path):
    clock = Clock()
    guard = dog(tmp_path, clock)
    stuck = threading.Event()
    other = threading.Thread(target=stuck.wait, name="sign-in", daemon=True)
    other.start()
    try:
        said = run_checks(guard, clock, 600)  # ten minutes with no look
    finally:
        stuck.set()
    assert said.count(True) == 1 and said.index(True) == 5  # at 180 s, not before, and only once
    text = (tmp_path / watchdog.FILE).read_text(encoding="utf-8")
    assert "2026-12-16 13:18:53 el bucle de cada minuto lleva 180 s sin correr" in text
    assert "Current thread 0x" in text and "Thread 0x" in text  # this thread and the others, the stuck one too
    assert "test_desktop_watchdog_v3.py" in text  # where each one was: file names and lines
    guard.beat()
    assert "volvió a correr tras 600 s sin hacerlo" in (tmp_path / watchdog.FILE).read_text(encoding="utf-8")
    assert not any(run_checks(guard, clock, 150))  # a new start: the next stall is reported anew
    assert run_checks(guard, clock, 60).count(True) == 1


def test_the_report_holds_no_value_of_any_variable(tmp_path):
    """faulthandler writes function, file and line: what a sensor read in its variables never reaches the file."""
    clock = Clock()
    guard = dog(tmp_path, clock)
    private = "Quedada del sábado en el bar, contraseña 1234"

    def holding_a_secret():
        assert private
        return run_checks(guard, clock, 200)

    assert any(holding_a_secret())
    text = (tmp_path / watchdog.FILE).read_text(encoding="utf-8")
    assert "holding_a_secret" in text and "Quedada" not in text and "1234" not in text


def test_a_pc_that_slept_is_not_a_stall(tmp_path):
    """After a night asleep the watchdog's own check comes hours late: the look gets its full time again."""
    clock = Clock()
    guard = dog(tmp_path, clock)
    run_checks(guard, clock, 60)
    clock.advance(8 * 3600)
    assert guard.check() is False
    assert not any(run_checks(guard, clock, 150))
    guard.beat()
    assert not (tmp_path / watchdog.FILE).exists()


def test_a_big_file_keeps_its_end_from_the_start_of_a_line(tmp_path, monkeypatch):
    monkeypatch.setattr(watchdog, "MAX_BYTES", 2000)
    monkeypatch.setattr(watchdog, "KEEP_BYTES", 1000)
    path = tmp_path / watchdog.FILE
    path.write_text("".join(f"línea antigua {number:04d}\n" for number in range(400)), encoding="utf-8")
    clock = Clock()
    guard = dog(tmp_path, clock)
    assert any(run_checks(guard, clock, 200))
    text = path.read_text(encoding="utf-8")
    assert text.startswith("línea antigua ") and "línea antigua 0000" not in text and "línea antigua 0399" in text
    assert "sin correr" in text and not (tmp_path / "stall.tmp").exists()


def test_a_folder_that_cannot_be_written_never_breaks_the_app(tmp_path):
    clock = Clock()
    guard = Watchdog(tmp_path / "file-in-the-way" / "sub", clock=clock, now=lambda: NOON)
    (tmp_path / "file-in-the-way").write_text("x", encoding="utf-8")
    assert run_checks(guard, clock, 200).count(True) == 1  # noticed, even with nowhere to write it
    guard.beat()
    assert Watchdog(None, clock=clock).check() is False


def test_its_thread_checks_on_its_own_and_stops_with_the_app(tmp_path):
    guard = Watchdog(tmp_path, stall_seconds=0.2, check_seconds=0.05)
    guard.start()
    try:
        for _ in range(100):
            if (tmp_path / watchdog.FILE).exists():
                break
            threading.Event().wait(0.05)
    finally:
        guard.stop()
    guard.thread.join(2)
    assert not guard.thread.is_alive() and guard.thread.daemon
    assert "sin correr" in (tmp_path / watchdog.FILE).read_text(encoding="utf-8")


def test_the_minute_s_look_beats_first_and_the_app_starts_and_stops_the_watchdog():
    """Wired into the app: the beat comes before anything that could fail or wait in the minute's look."""
    source = app.App.every_minute.__code__.co_names
    assert source.index("watchdog") < source.index("look_with_sensors")
    assert "watchdog" in app.App.run.__code__.co_names and "watchdog" in app.App.quit.__code__.co_names
