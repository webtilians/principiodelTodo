"""The app's own watchdog (0.5.3): when the minute's look stops, it writes where every thread was.

On 16/12/2026, after the chats sensor was switched on, the app stayed open and its window answered, but no sensor looked
for an hour and no error was left anywhere. It did not happen again when tried, so its cause is still unknown
(docs/INFINITO_OPENCLAW_OC02_LIVE_2026-12-16.md, section 6.4). This thread is there for the next time.

- The minute's look (App.every_minute) beats on each run, paused or not, whatever the sensors do.
- A thread of its own checks every 30 seconds. When three minutes pass with no beat, it appends to stall.log, in the
  app's folder, the time, how long it has been quiet and the Python stack of every thread: function names, file names
  and line numbers, never a value (faulthandler writes no variables, so nothing a sensor read can end up there).
- One report per stall. When the look runs again, one line says after how long. A gap in its own checks means the PC
  slept, and the next beat is waited for afresh rather than taken for a stall.
- stall.log keeps its last 128 KB once it passes 256 KB. Writing it never takes the app down.
"""
import faulthandler
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

FILE = "stall.log"
STALL_SECONDS = 180  # three missed looks: a slow minute (a 30-second notification, a busy PC) is never one
CHECK_SECONDS = 30
SLEPT_FACTOR = 4  # a check that came this many intervals late means the PC was asleep, not the app stuck
MAX_BYTES = 256 * 1024
KEEP_BYTES = 128 * 1024


class Watchdog:
    def __init__(self, folder: Optional[Path], stall_seconds: float = STALL_SECONDS,
                 check_seconds: float = CHECK_SECONDS, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], datetime] = datetime.now):
        self.path = Path(folder) / FILE if folder is not None else None
        self.stall_seconds, self.check_seconds = stall_seconds, check_seconds
        self.clock, self.now = clock, now
        self.last_beat = self.last_check = clock()
        self.reported: Optional[float] = None  # when the stall being reported was noticed
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def beat(self) -> None:
        """The minute's look ran. If a stall had been reported, says after how long it ended."""
        with self.lock:
            now = self.clock()
            quiet, was_reported = now - self.last_beat, self.reported is not None
            self.last_beat, self.reported = now, None
        if was_reported:
            self._append(f"{self.now():%Y-%m-%d %H:%M:%S} el bucle de cada minuto volvió a correr tras "
                         f"{quiet:.0f} s sin hacerlo\n\n")

    def check(self) -> bool:
        """One check: True when it has just written a report."""
        with self.lock:
            now = self.clock()
            late, self.last_check = now - self.last_check, now
            if late > self.check_seconds * SLEPT_FACTOR:
                self.last_beat = now  # the PC slept: the look gets its full time again after waking
                return False
            quiet = now - self.last_beat
            if quiet < self.stall_seconds or self.reported is not None:
                return False
            self.reported = now
        self._report(quiet)
        return True

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="infinito-watchdog", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()

    def _run(self) -> None:
        while not self.stopping.wait(self.check_seconds):
            try:
                self.check()
            except Exception:  # noqa: BLE001  # the watchdog never takes the app down
                pass

    def _report(self, quiet: float) -> None:
        if self.path is None:
            return
        try:
            self._trim()
            with open(self.path, "a", encoding="utf-8") as file:
                file.write(f"{self.now():%Y-%m-%d %H:%M:%S} el bucle de cada minuto lleva {quiet:.0f} s sin correr; "
                           "dónde estaba cada hilo (lo más reciente primero):\n")
                file.flush()
                faulthandler.dump_traceback(file=file, all_threads=True)
                file.write("\n")
        except (OSError, ValueError, RuntimeError):
            pass  # a folder that cannot be written leaves no report, never a broken app

    def _append(self, line: str) -> None:
        if self.path is None:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as file:
                file.write(line)
        except OSError:
            pass

    def _trim(self) -> None:
        try:
            if self.path.stat().st_size <= MAX_BYTES:
                return
        except FileNotFoundError:
            return
        with open(self.path, "rb") as file:
            file.seek(-KEEP_BYTES, 2)
            kept = file.read()
        kept = kept[kept.find(b"\n") + 1:]  # from the start of a line
        temporary = self.path.with_suffix(".tmp")
        temporary.write_bytes(kept)
        temporary.replace(self.path)
