"""Phase 5, part A of M3 (docs/INFINITO_M3_LOCAL_LABELS_PROTOCOL_2026-11-29.md): lending the PC to a local model while
the person is away, and giving it back the moment they return.

Not a sensor: nothing it reads leaves the PC, and it sends nothing. It is off until the person switches it on in
Ajustes («Prestar el PC a INFINITO cuando no lo uso»). Then, while some work waits (a worker in cognition/local.py says
so in wanted.json), it opens a window when every condition below holds, and publishes it in resources.json with a lease
of LEASE_SECONDS: a worker treats a lapsed lease as closed, so if this app stops, the work stops within that time.

The window opens only when the PC is plugged in, unused for OPEN_AFTER_IDLE seconds, with the CPU under OPEN_UNDER_CPU
in the last two looks, the RAM under OPEN_UNDER_RAM and the graphics card under OPEN_UNDER_GPU; and with no general
pause, no «No registrar durante una hora» and inside the hours the person allows. It closes when the person touches a
key or the mouse, the PC is unplugged, the RAM reaches CLOSE_AT_RAM or the card CLOSE_AT_GPU. What cannot be read never
counts as fine: an unknown charger, RAM or card keeps the window closed (invariant 11 of the dossier). The CPU does not
close it, because while it is open the load is the work's own, and the standard library cannot tell Ollama's CPU from
the rest. Every number is the protocol's proposal, checked at its gate.

It reads nothing while it is off, paused, outside the hours or with no work waiting. Otherwise it looks once a minute
while closed (with the sensors' timer), so the CPU's two figures take three looks, and every OPEN_EVERY seconds while
open; the card is read only when everything else already lets the window open, and at most every GPU_EVERY seconds
while it is open.
"""
import json
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from .sensors.resources import cpu_percent

FILE = "resources.json"
WANTED = "wanted.json"
VERSION = 1

OPEN_AFTER_IDLE = 600  # seconds without a key or the mouse
CLOSE_UNDER_IDLE = 5
OPEN_UNDER_CPU = 25  # percent, in each of the last two looks
OPEN_UNDER_RAM = 80
CLOSE_AT_RAM = 90
OPEN_UNDER_GPU = 75  # degrees
CLOSE_AT_GPU = 83
LEASE_SECONDS = 10
OPEN_EVERY = 2
CLOSED_EVERY = 60
GPU_EVERY = 10
GPU_STALE = 30  # a reading of the card older than this is not known any more
WANTED_FOR = 900  # a worker's request lasts this long unless it renews it

FREE = "Libre: el PC está prestado."
TRIES, TRY_WAIT = 10, 0.01  # Windows refuses to replace or read a file another process has open for that instant


def read_text(path: Path) -> str:
    """The file's text, trying again for a moment if Windows says another process has it; FileNotFoundError as is."""
    for attempt in range(TRIES):
        try:
            return Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            raise
        except PermissionError:
            if attempt == TRIES - 1:
                raise
            time.sleep(TRY_WAIT)
    raise PermissionError(path)


def replace(temporary: Path, path: Path) -> None:
    """os.replace, trying again for a moment while the worker happens to be reading the file."""
    for attempt in range(TRIES):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == TRIES - 1:
                raise
            time.sleep(TRY_WAIT)


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def within(hours, at: datetime) -> bool:
    """Whether the hour of at is inside [from, until) on the local clock; None or [] is any hour, and 22 to 7 crosses
    midnight."""
    if not hours:
        return True
    start, end = int(hours[0]) % 24, int(hours[1]) % 24
    if start == end:
        return True
    return start <= at.hour < end if start < end else (at.hour >= start or at.hour < end)


def hours_said(hours) -> str:
    return "a cualquier hora" if not hours or int(hours[0]) % 24 == int(hours[1]) % 24 else (
        f"de {int(hours[0]) % 24:02d}:00 a {int(hours[1]) % 24:02d}:00")


def read_hours(start: str, end: str):
    """The hours the person writes in Ajustes: (hours, None), with None for any hour, or (None, what is wrong)."""
    start, end = str(start).strip(), str(end).strip()
    if not start and not end:
        return None, None
    if not start or not end:
        return None, "Pon las dos horas, o deja las dos vacías para cualquier hora."
    try:
        hours = [int(start), int(end)]
    except ValueError:
        return None, "Las horas van de 0 a 23."
    if not all(0 <= hour <= 23 for hour in hours):
        return None, "Las horas van de 0 a 23."
    return hours, None


def wanted(folder: Path, now: datetime) -> bool:
    """Whether a worker asked for the window in the last WANTED_FOR seconds (cognition/local.py writes it)."""
    try:
        said = json.loads(read_text(Path(folder) / WANTED))
        asked = datetime.fromisoformat(str(said["wanted_at"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if asked.tzinfo is None:
        asked = asked.replace(tzinfo=now.tzinfo)
    return -60 <= (now - asked).total_seconds() < WANTED_FOR  # a minute of clock skew is allowed


def settled(settings: dict, asked: bool, now: datetime) -> Optional[str]:
    """What closes the window before anything is read: the switch, the pauses, the hours and whether work waits."""
    if not settings.get("lend"):
        return "Apagado."
    if settings.get("paused"):
        return "En pausa."
    if settings.get("quiet"):
        return "Sin registrar durante una hora."
    if not within(settings.get("hours"), now):
        return f"Fuera de las horas permitidas ({hours_said(settings.get('hours'))})."
    if not asked:
        return "Sin trabajo esperando."
    return None


def closed_because(is_open: bool, idle: Optional[float], cpus, ram: Optional[float], plugged: Optional[bool],
                   card: Optional[float], settings: dict, asked: bool, now: datetime, card_read: bool = True
                   ) -> Optional[str]:
    """Why the window is (or must be) closed, in the person's words, or None when it may be open. With card_read False
    every condition but the card's is checked, so the card is read only when it alone decides."""
    why = settled(settings, asked, now)
    if why:
        return why
    if plugged is None:
        return "No sé si el PC está enchufado."
    if not plugged:
        return "Con batería: nunca trabaja así."
    if is_open:
        if idle is None or idle < CLOSE_UNDER_IDLE:
            return "Estás usando el PC."
        if ram is None or ram >= CLOSE_AT_RAM:
            return "La RAM está casi llena." if ram is not None else "No sé cuánta RAM queda."
    else:
        if idle is None or idle < OPEN_AFTER_IDLE:
            return (f"Esperando a que no uses el PC durante {OPEN_AFTER_IDLE // 60} minutos." if idle is not None
                    else "No sé si estás usando el PC.")
        recent = list(cpus)[-2:]
        if len(recent) < 2 or any(value is None or value >= OPEN_UNDER_CPU for value in recent):
            return "La CPU está ocupada, o aún no la he mirado dos veces."
        if ram is None or ram >= OPEN_UNDER_RAM:
            return "La RAM está ocupada." if ram is not None else "No sé cuánta RAM queda."
    if not card_read:
        return None
    if card is None:
        return "No sé la temperatura de la gráfica."
    limit = CLOSE_AT_GPU if is_open else OPEN_UNDER_GPU
    if card >= limit:
        return f"La gráfica está a {card:.0f} °C."
    return None


class Planner:
    """Looks, decides and publishes. reader is sensors.readings (or a fake in the tests); clock gives a local datetime
    with its time zone."""

    def __init__(self, folder: Path, reader, clock: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self.folder, self.reader, self.clock = Path(folder), reader, clock
        self.open = False
        self.cpus = deque(maxlen=2)
        self.times = None
        self.card: Optional[float] = None
        self.card_at: Optional[datetime] = None
        self.reason = "Apagado."
        self.published = False
        self._last_reason: Optional[str] = None

    def next_look(self) -> int:
        return OPEN_EVERY if self.open else CLOSED_EVERY

    def _card(self, now: datetime, fresh: bool) -> Optional[float]:
        if fresh or self.card_at is None or (now - self.card_at).total_seconds() >= GPU_EVERY:
            found = self.reader.gpu()
            self.card, self.card_at = (found[0] if found else None), now
        if self.card_at is None or (now - self.card_at).total_seconds() > GPU_STALE:
            return None
        return self.card

    def look(self, settings: dict) -> dict:
        """One look. settings: lend, paused, quiet, hours. Returns what it published (or would have)."""
        now = self.clock()
        asked = bool(settings.get("lend")) and wanted(self.folder, now)
        why = settled(settings, asked, now)
        if why:  # nothing is read: the CPU's two looks start again when they are needed
            self.cpus.clear()
            self.times = None
            return self.close(why, now)
        idle, ram, plugged = self.reader.idle_seconds(), self.reader.memory_load(), self.reader.plugged_in()
        if not self.open:  # the first look only starts the count: the CPU's figures come from the next two
            times = self.reader.system_times()
            if self.times is not None:
                self.cpus.append(cpu_percent(self.times, times))
            self.times = times
        why = closed_because(self.open, idle, self.cpus, ram, plugged, None, settings, asked, now, card_read=False)
        card = None
        if why is None:
            card = self._card(now, fresh=not self.open)
            why = closed_because(self.open, idle, self.cpus, ram, plugged, card, settings, asked, now)
        load = {"cpu": None if not self.cpus or self.cpus[-1] is None else round(self.cpus[-1]),
                "ram": None if ram is None else round(ram), "gpu_temp": None if card is None else round(card)}
        if why is None:
            self.open, self.reason = True, FREE
            return self._publish({"open": True, "reason": FREE, "lease_until": _iso(now + timedelta(
                seconds=LEASE_SECONDS)), "load": load}, now)
        returned = None
        if self.open and why == "Estás usando el PC." and idle is not None:
            returned = _iso(now - timedelta(seconds=idle))  # when the person came back, for the gate's timing
        return self.close(why, now, load, returned)

    def close(self, why: str, now: Optional[datetime] = None, load: Optional[dict] = None,
              returned: Optional[str] = None) -> dict:
        now = now or self.clock()
        was_open = self.open
        if was_open:
            self.cpus.clear()  # what the CPU did before it opened says nothing now
            self.times = None
        self.open, self.reason = False, why
        said = {"open": False, "reason": why, "lease_until": None, "load": load or {}}
        if returned:
            said["returned_at"] = returned
        if not was_open and self.published and why == self._last_reason:
            return {**said, "version": VERSION, "written_at": _iso(now)}  # nothing changed: no need to write it again
        return self._publish(said, now)

    def _publish(self, said: dict, now: datetime) -> dict:
        body = {"version": VERSION, **said, "written_at": _iso(now),
                "limits": {"ram": CLOSE_AT_RAM, "gpu_temp": CLOSE_AT_GPU}}
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / FILE
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        replace(temporary, path)
        self.published, self._last_reason = True, said["reason"]
        return body
