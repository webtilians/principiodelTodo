"""Phase 4: the PC's passive sensors, by consent (docs/INFINITO_DESKTOP_DOSSIER_2026-11-27.md, F4).

Every sensor starts off. Each has its switch in Ajustes and its capability in the app's sign-in: switching one on asks
the person, on the server's sign-in page, for that capability, and the sensor only looks once the server has given it.
The person can switch any of them off in Ajustes or on their Apps page, pause them all, or stop them for an hour.

What they read stays on the PC: how long since a key was touched (never which), the title of the window in front
(only to compare with the person's rules, and dropped at once) and the CPU and RAM in use. What leaves the PC is the
episode, as an observed Device API event, and the server writes its words (src/infinito3/remote_device_pc.py).
The episode still open is kept between two starts in sensors.json, in the app's folder, with no title in it.

Since phase 6, the notifications sensor (notifications.py) collects the notifications of the apps the person chooses,
every second and not every minute: an app may withdraw its notification as soon as it is read. What its open
episodes hold is never written to disk; sensors.json keeps only the id of the last notification it looked at.

Since OC-02, the chats sensor (chats.py) takes the conversations OpenClaw saw on this PC (WhatsApp first) from
INFINITO's inbox here (src/infinito3/openclaw_inbox.py): nothing of them is written to sensors.json either.
"""
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from . import activity, chats, notifications, projects, resources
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
    "notifications": {"capability": notifications.CAPABILITY, "title": "Notificaciones de apps",
                      "reads": "Cada segundo, las notificaciones nuevas del centro de notificaciones de Windows, "
                               "solo de las apps que elijas (sin tocar nada: no las borra ni las marca). Lo que parezca "
                               "un código de verificación, un PIN o una contraseña se descarta entero en el PC.",
                      "sends": "Por cada app y conversación, tras 15 minutos sin otra: de qué app, de quién, cuántas y, "
                               "si lo eliges, el texto de las 6 primeras."},
    "chats": {"capability": chats.CAPABILITY, "title": "Chats de OpenClaw (WhatsApp)",
              "reads": "Cada minuto, las conversaciones que OpenClaw vio en este PC con el complemento de INFINITO, "
                       "desde que lo enciendes (lo de antes no se lee). OpenClaw solo escucha: no responde ni marca "
                       "como leído. Lo que parezca un código o una contraseña se descarta en el PC.",
              "sends": "Por cada conversación, tras 15 minutos sin mensajes: el canal, con quién o qué grupo, cuántos "
                       "recibiste y enviaste, qué tipo de adjuntos y, si lo eliges, el texto de los 6 primeros."},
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
        self.notifications = notifications.Collector(kept.get("notifications_after"))
        self.chats = chats.Chats()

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
                "times": list(self.times) if self.times else None,
                "notifications_after": self.notifications.after}  # an id: nothing any notification said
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
        """A pause or the app closing: what was already an episode is kept, and the next look starts afresh. The
        notifications that arrive until then are never read: the next look starts from the newest."""
        found = self.stop_one("activity", keep=True) + self.stop_one("resources", keep=True)
        found += self._notification_events(self.notifications.close())
        found += self.chats.stop(self.device_id, self.zone, time.time())
        self.last, self.times, self.notifications.after = None, None, None
        self.save()
        return found

    def looking(self) -> bool:
        """Whether any sensor is in the middle of something a pause has to end."""
        return (self.last is not None or self.notifications.after is not None or bool(self.notifications.open)
                or self.chats.since is not None)

    def _notification_events(self, closed: List[dict]) -> List[dict]:
        return [event for episode in closed for event in notifications.events(episode, self.device_id, self.zone)]

    def look_notifications(self, on: bool, apps: Dict[str, bool], texts: bool, rules: List[dict],
                           now: Optional[float] = None) -> List[dict]:
        """One look of the notifications sensor (every NOTIFY_SECONDS): the events of the episodes that ended.

        Off, it reads nothing, and what it had open goes unsent. On, its first look only finds where Windows'
        database is, so nothing from before is ever read."""
        at = time.time() if now is None else now
        if not on:
            if self.notifications.after is not None or self.notifications.open:
                self.notifications.open, self.notifications.after = {}, None
                self.save()
            return []
        read = self.reader.notifications(self.notifications.after)
        if read is None:  # Windows' database could not be read: nothing is lost, the next look tries again
            return self._notification_events(self.notifications.add([], apps, texts, rules, at))
        newest, rows = read
        first = self.notifications.after is None
        closed = [] if first else self.notifications.add(rows, apps, texts, rules, at,
                                                         getattr(self.reader, "app_name", lambda app_id: None))
        if newest != self.notifications.after:
            self.notifications.after = newest
            self.save()
        return self._notification_events(closed)

    def look_chats(self, on: bool, texts: bool, now: Optional[float] = None) -> List[dict]:
        """One look of the chats sensor (every minute): the events of the conversations that closed."""
        return self.chats.look(on, texts, self.device_id, self.zone, time.time() if now is None else now)

    def open_minutes(self) -> Dict[str, int]:
        """How many minutes each sensor's open episode has, for the panel; for the notifications, how many wait in
        their open episodes."""
        found = {name: (episodes.open or {}).get("minutes", 0)
                 for name, episodes in (("activity", self.activity.episodes), ("resources", self.resources.episodes))}
        found["notifications"] = self.notifications.waiting()
        found["chats"] = self.chats.waiting()
        return found
