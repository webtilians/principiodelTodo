"""Phase 4: the PC's passive sensors, by consent (docs/INFINITO_DESKTOP_DOSSIER_2026-11-27.md, F4).

Every sensor starts off. Each has its switch in Ajustes and its capability in the app's sign-in: switching one on asks
the person, on the server's sign-in page, for that capability, and the sensor only looks once the server has given it.
The person can switch any of them off in Ajustes or on their Apps page, pause them all, or stop them for an hour.

What they read stays on the PC: how long since a key was touched (never which), the title of the window in front
(only to compare with the person's rules, and dropped at once) and the CPU and RAM in use. What leaves the PC is the
episode, as an observed Device API event, and the server writes its words (src/infinito3/remote_device_pc.py).
The episode still open is kept between two starts in sensors.json, in the app's folder, with no title in it.
"""
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from . import activity, projects, resources
from .episodes import MIN_MINUTES, MINUTE

FILE = "sensors.json"
# The sensors, in the order the panel shows them. «projects» adds labels to the activity's episodes: it needs it on.
SENSORS: Dict[str, dict] = {
    "activity": {"capability": activity.CAPABILITY, "title": "Actividad del PC",
                 "reads": "Cada minuto, cuánto hace que se tocó una tecla o el ratón (nunca cuál).",
                 "sends": "Cada rato de uso de 15 minutos o más: cuánto tiempo y de qué hora a qué hora."},
    "projects": {"capability": activity.CAPABILITY, "title": "Proyectos", "needs": "activity",
                 "reads": "Cada minuto de uso, el título de la ventana en primer plano, solo para compararlo con tus "
                          "reglas. No se guarda ni se envía.",
                 "sends": "El nombre del proyecto de tu regla que casó, con su tiempo, si llega a 15 minutos. Lo que "
                          "no casa con ninguna regla no se registra."},
    "resources": {"capability": resources.CAPABILITY, "title": "Recursos del PC",
                  "reads": "Cada minuto, cuánta CPU y cuánta RAM están en uso.",
                  "sends": "Cada rato de 15 minutos o más con la CPU al 50 % o la RAM al 85 %: la media de las dos y "
                           "de qué hora a qué hora."},
}


def capabilities(on: Iterable[str]) -> List[str]:
    """What the switched-on sensors need the app's sign-in to have."""
    return sorted({SENSORS[name]["capability"] for name in on if name in SENSORS})


def working(on: Iterable[str], granted: Iterable[str]) -> Set[str]:
    """The sensors that look: switched on, with their capability given by the server, and what they need on too."""
    on, granted = set(on), set(granted)
    found = {name for name in on if name in SENSORS and SENSORS[name]["capability"] in granted}
    return {name for name in found if SENSORS[name].get("needs", name) in found}


class Recorder:
    """What the working sensors make of each minute: the events of the episodes that ended, to queue and send."""

    def __init__(self, folder: Optional[Path], device_id: str, reader, zone=None, min_minutes: int = MIN_MINUTES):
        self.path = Path(folder) / FILE if folder is not None else None
        self.device_id, self.reader, self.zone, self.min_minutes = device_id, reader, zone, min_minutes
        kept = self._load()
        self.activity = activity.Activity(kept.get("activity"), min_minutes=min_minutes)
        self.resources = resources.Resources(kept.get("resources"), min_minutes=min_minutes)
        self.last: Optional[float] = kept.get("last")
        self.times = tuple(kept["times"]) if kept.get("times") else None

    def _load(self) -> dict:
        try:
            kept = json.loads(self.path.read_text(encoding="utf-8")) if self.path else {}
        except (OSError, ValueError):
            kept = {}
        return kept if isinstance(kept, dict) else {}

    def save(self) -> None:
        if self.path is None:
            return
        data = {"activity": self.activity.episodes.open, "resources": self.resources.episodes.open, "last": self.last,
                "times": list(self.times) if self.times else None}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(self.path)

    def _events(self, which: str, closed: List[dict]) -> List[dict]:
        found = []
        for episode in closed:
            if which == "activity":
                found += activity.events(episode, self.device_id, self.min_minutes, self.zone)
            else:
                found += resources.events(episode, self.device_id, self.zone)
        return found

    def look(self, on: Set[str], rules: List[dict], now: Optional[float] = None) -> List[dict]:
        """One minute's look of the working sensors (on). Nothing is read for a sensor that is off."""
        at = time.time() if now is None else now
        elapsed = at - self.last if self.last else MINUTE
        found: List[dict] = []
        if "activity" in on:
            idle = self.reader.idle_seconds()
            label = None
            if "projects" in on and activity.in_use(idle, elapsed):
                label = projects.label_for(self.reader.foreground_title(), rules)  # the title goes here
            found += self._events("activity", self.activity.look(at, idle, elapsed, label))
        else:
            found += self.stop_one("activity")
        if "resources" in on:
            times = self.reader.system_times()
            cpu = resources.cpu_percent(self.times, times) if elapsed <= 3 * MINUTE else None
            self.times = times
            found += self._events("resources", self.resources.look(at, cpu, self.reader.memory_load()))
        else:
            found += self.stop_one("resources")
            self.times = None
        self.last = at if on else None
        self.save()
        return found

    def stop_one(self, which: str, keep: bool = False) -> List[dict]:
        """Ends one sensor's episode: kept as an event (keep), or dropped unsent, as when it is switched off."""
        episodes = self.activity.episodes if which == "activity" else self.resources.episodes
        closed = episodes.close()
        return self._events(which, closed) if keep else []

    def stop(self) -> List[dict]:
        """A pause or the app closing: what was already an episode is kept, and the next look starts afresh."""
        found = self.stop_one("activity", keep=True) + self.stop_one("resources", keep=True)
        self.last, self.times = None, None
        self.save()
        return found

    def open_minutes(self) -> Dict[str, int]:
        """How many minutes each sensor's open episode has, for the panel."""
        return {name: (episodes.open or {}).get("minutes", 0)
                for name, episodes in (("activity", self.activity.episodes), ("resources", self.resources.episodes))}
