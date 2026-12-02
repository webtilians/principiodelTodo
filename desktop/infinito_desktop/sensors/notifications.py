"""Sensor 4 (phase 6): the notifications that reach the PC, from the apps the person chooses (pc.notifications).

Windows keeps the notifications still in its notification centre in a database of the user's own,
%LOCALAPPDATA%\\Microsoft\\Windows\\Notifications\\wpndatabase.db. While this sensor is on, the app opens it read-only
every NOTIFY_SECONDS and takes only what arrived since its last look: it never writes to it, never dismisses anything,
and never reads what was there before it was switched on, during a pause or while the app was closed. An app that
withdraws its notification once it is read (WhatsApp does, when the chat is opened) may withdraw it before the next
look, and that one is not seen. The database is Windows' own and undocumented: a Windows update may change it, and then
the sensor reads nothing and the panel says so [verificar after each feature update].

Each notification, on the PC:
- whose it is: the app's name, from Windows' id of the app (WhatsApp, Outlook...) or, for a browser's, from the site
  that sent it (web.whatsapp.com is WhatsApp);
- what kind of app it is: message, mail, calendar, system or other;
- whether the person chose that app: a message, mail or calendar app is collected unless the person unticks it, and
  any other only if the person ticks it (Ajustes → Elegir apps);
- whether it looks like a code or a secret: what the memory's own filter refuses (src/infinito3/safety.py) or a
  verification code (CODE_WORDS next to a code). Then it is dropped whole, counted and never kept nor sent;
- its title (the chat, the sender) and its text, cleaned as the server cleans them (remote_device_pc.clean_line).

The notifications of one app and one title join into one episode while each comes less than GAP_MINUTES after the one
before; a longer quiet, MAX_SPAN_HOURS, MAX_COUNT, a pause or the app closing ends it, and it goes as one event with
how many there were and, unless the person said no, the first MAX_TEXTS texts. An open episode lives only in the app's
memory, never on disk: sensors.json keeps only the id of the last notification looked at.
"""
import os
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .events import episode_event

CAPABILITY = "pc.notifications"
# WhatsApp withdraws a notification as soon as its chat is read: a look a second misses almost none. One look
# took 1.0 ms and reading the session's permission 0.25 ms on Enrique's PC (02/12/2026): 0.13 % of a core.
NOTIFY_SECONDS = 1
GAP_MINUTES = 15  # (proposal, as the other sensors' episodes)
MAX_SPAN_HOURS = 12
MAX_COUNT = 200  # (the server takes up to 500)
MAX_TEXTS = 6  # as the server (remote_device_pc.MAX_NOTIFICATION_TEXTS)
MAX_TEXT = 240
MAX_TITLE = 80
MAX_APP = 40
MAX_ROWS = 200  # read at most this many in one look; the next look goes on from there
MAX_PAYLOAD = 64 * 1024
MAX_AGE_SECONDS = 7 * 86400  # as the server takes an event
FILETIME_EPOCH = 116444736000000000  # 1601-01-01 to 1970-01-01, in 100-nanosecond steps
CATEGORIES = ("message", "mail", "calendar", "system", "other")
COMMUNICATION = ("message", "mail", "calendar")
SAID = {"message": "mensajes", "mail": "correo", "calendar": "calendario", "system": "sistema", "other": "otras"}

# A piece of Windows' id of the app (or of its name), its name for the person and what kind of app it is. The first
# that matches wins: the order matters.
KNOWN: Tuple[Tuple[str, str, str], ...] = (
    ("windows.systemtoast", "Windows", "system"), ("windows.defender", "Seguridad de Windows", "system"),
    ("securitycenter", "Seguridad de Windows", "system"), ("powershell", "PowerShell", "system"),
    ("whatsapp", "WhatsApp", "message"), ("telegram", "Telegram", "message"), ("signal", "Signal", "message"),
    ("messenger", "Messenger", "message"), ("teams", "Microsoft Teams", "message"), ("slack", "Slack", "message"),
    ("discord", "Discord", "message"), ("skype", "Skype", "message"), ("yourphone", "Enlace Móvil", "message"),
    ("phonelink", "Enlace Móvil", "message"), ("enlace móvil", "Enlace Móvil", "message"), ("zoom", "Zoom", "message"),
    ("windowslive.calendar", "Calendario", "calendar"), ("google calendar", "Google Calendar", "calendar"),
    ("calendar", "Calendario", "calendar"), ("calendario", "Calendario", "calendar"),
    ("windowslive.mail", "Correo", "mail"), ("outlook", "Outlook", "mail"), ("thunderbird", "Thunderbird", "mail"),
    ("gmail", "Gmail", "mail"), ("correo", "Correo", "mail"),
    ("microsoft.windows.", "Windows", "system"), ("windows.", "Windows", "system"),
)
BROWSERS: Tuple[Tuple[str, str], ...] = (("msedge", "Microsoft Edge"), ("chrome", "Google Chrome"),
                                        ("firefox", "Firefox"), ("brave", "Brave"), ("opera", "Opera"),
                                        ("vivaldi", "Vivaldi"))
SITES: Tuple[Tuple[str, str, str], ...] = (
    ("whatsapp.com", "WhatsApp", "message"), ("telegram.org", "Telegram", "message"),
    ("mail.google.com", "Gmail", "mail"), ("calendar.google.com", "Google Calendar", "calendar"),
    ("outlook.", "Outlook", "mail"), ("teams.microsoft.com", "Microsoft Teams", "message"),
    ("teams.live.com", "Microsoft Teams", "message"), ("slack.com", "Slack", "message"),
    ("discord.com", "Discord", "message"), ("messenger.com", "Messenger", "message"),
)
SITE = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", re.I)

# A verification code, a PIN or a password in a notification: the words, and something shaped like a code near them.
CODE_WORDS = re.compile(
    r"\b(?:c[oó]digo|code|otp|2fa|mfa|verificaci[oó]n|verification|verify|verifica|confirmaci[oó]n|confirmation|"
    r"contrase(?:ñ|n)a|password|passcode|clave|pin|token|autenticaci[oó]n|authentication|seguridad|security|acceso|"
    r"access|login|log in|sign in|inicio de sesi[oó]n)\b", re.I)
CODE = re.compile(r"(?<![\w.,:/-])(?:[A-Za-z]{1,3}-)?\d(?:[ -]?\d){3,7}(?![\w.,:/-])")
MIXED = re.compile(r"(?<![\w-])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,10}(?![\w-])")
YEAR = re.compile(r"(?:19|20)\d{2}")


# Reading Windows' database.

def database_path() -> Optional[Path]:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "Microsoft" / "Windows" / "Notifications" / "wpndatabase.db" if base else None


def _connect(path: Optional[Path]):
    import sqlite3

    if path is None or not Path(path).is_file():
        return None
    try:
        # Read-only: the app never writes to Windows' database, and a lock held by Windows makes it wait, not fail.
        return sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=2)
    except sqlite3.Error:
        return None


def filetime_seconds(value) -> Optional[float]:
    if type(value) is not int or value <= FILETIME_EPOCH:
        return None
    return (value - FILETIME_EPOCH) / 10_000_000


def read_database(path: Optional[Path], after: Optional[int], limit: int = MAX_ROWS) -> Optional[Tuple[int, List[dict]]]:
    """(how far it read, the notifications that arrived after the id «after», oldest first), or None if it cannot read.

    With after None (the first look since the sensor was switched on, a pause or a start) it reads nothing but where
    the database is: what was there before is never read. A database that went back (Windows emptied it) starts afresh
    the same way."""
    import sqlite3

    connection = _connect(path)
    if connection is None:
        return None
    try:
        newest = connection.execute("SELECT MAX(Id) FROM Notification").fetchone()[0] or 0
        if after is None or newest < after:
            return int(newest), []
        rows = connection.execute(
            "SELECT n.Id, h.PrimaryId, n.ArrivalTime, n.Payload FROM Notification n JOIN NotificationHandler h "
            "ON h.RecordId = n.HandlerId WHERE n.Type = 'toast' AND n.Id > ? AND n.Id <= ? ORDER BY n.Id LIMIT ?",
            (after, newest, limit)).fetchall()
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    found = [{"id": int(row[0]), "app_id": str(row[1] or ""), "at": filetime_seconds(row[2]), "payload": row[3]}
             for row in rows]
    return (found[-1]["id"] if len(found) == limit else int(newest)), found


def read_apps(path: Optional[Path]) -> List[Tuple[str, bool]]:
    """Windows' id of every app that may notify on this PC, and whether it has something in the notification centre
    now (any kind: a notification, a badge...). Only the ids: nothing any of them said."""
    import sqlite3

    connection = _connect(path)
    if connection is None:
        return []
    try:
        rows = connection.execute(
            "SELECT h.PrimaryId, EXISTS(SELECT 1 FROM Notification n WHERE n.HandlerId = h.RecordId) "
            "FROM NotificationHandler h").fetchall()
    except sqlite3.Error:
        return []
    finally:
        connection.close()
    return [(str(app_id), bool(has)) for app_id, has in rows if app_id]


# What one notification says.

def parse(payload) -> Optional[dict]:
    """The lines of a toast and its attribution (a browser puts the site there), or None for what is not one."""
    if isinstance(payload, (bytes, bytearray)):
        if len(payload) > MAX_PAYLOAD:
            return None
        text = bytes(payload).decode("utf-8", "replace")
    elif isinstance(payload, str) and len(payload) <= MAX_PAYLOAD:
        text = payload
    else:
        return None
    if "<!DOCTYPE" in text or "<!ENTITY" in text:  # never expand an entity
        return None
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return None
    if root.tag != "toast":
        return None
    binding = next(root.iter("binding"), None)
    if binding is None:
        return None
    lines, attribution = [], None
    for node in binding.iter("text"):
        value = "".join(node.itertext())
        if node.get("placement") == "attribution":
            attribution = value
        elif value.strip():
            lines.append(value)
    return {"lines": lines, "attribution": attribution}


def clean(value: Optional[str], most: int) -> Optional[str]:
    """As the server cleans it, cut to what it takes, with «…» when it was longer."""
    from infinito3.remote_device_pc import clean_line

    line = clean_line(value or "")
    if not line:
        return None
    return line if len(line) <= most else line[:most - 1].rstrip() + "…"


def _app_name(value: str) -> Optional[str]:
    name = re.sub(r"[^\w .&+'()-]", "", value)
    name = " ".join(name.split())[:MAX_APP].strip()
    return name if name and re.match(r"\w", name) else None


def _derived(app_id: str) -> str:
    """A name from Windows' id when nothing else gives one: the program, or the package's own name."""
    if "\\" in app_id or "/" in app_id:
        last = re.sub(r"(?i)\.exe$", "", re.split(r"[\\/]", app_id)[-1])
    else:
        family = app_id.split("!")[0].split("_")[0]
        last = family.split(".")[-1] or family
    shorter = re.sub(r"(?i)(?:desktop|app)$", "", last)
    return shorter or last


def name_of(app_id: str, attribution: Optional[str] = None,
            display: Callable[[str], Optional[str]] = lambda app_id: None) -> Tuple[str, str]:
    """(the app's name for the person, its category). A browser's notification is the site's that sent it."""
    folded = app_id.casefold()
    browser = next((name for piece, name in BROWSERS if piece in folded), None)
    if browser:
        site = SITE.search(attribution or "")
        if site:
            host = site.group(0).casefold()
            for piece, name, category in SITES:
                if piece in host:
                    return name, category
            return (_app_name(host.removeprefix("www.")) or browser), "other"
        return browser, "other"
    shown = display(app_id) or ""
    for piece, name, category in KNOWN:
        if piece in folded or (shown and piece in shown.casefold()):
            return name, category
    return (_app_name(shown) or _app_name(_derived(app_id)) or "App"), "other"


def chosen(app: str, category: str, apps: Dict[str, bool]) -> bool:
    """Whether the person collects this app: their tick, or by default the apps of messages, mail and calendar."""
    return bool(apps[app]) if app in apps else category in COMMUNICATION


def looks_secret(text: str) -> bool:
    """What the memory would refuse, or a verification code: dropped whole on the PC, never queued nor sent."""
    from infinito3.safety import SafetyLevel, SensitiveInformationFilter

    if SensitiveInformationFilter().inspect(text).level == SafetyLevel.FORBIDDEN:
        return True
    if not CODE_WORDS.search(text):
        return False
    codes = [found.group(0) for found in CODE.finditer(text)]
    return any(not YEAR.fullmatch(code) for code in codes) or bool(MIXED.search(text))


# Notifications into episodes.

class Collector:
    """The episodes of the notifications, one per app and title. None of it is written to disk."""

    def __init__(self, after: Optional[int] = None, gap_minutes: int = GAP_MINUTES):
        self.after = after if type(after) is int else None
        self.gap = gap_minutes * 60
        self.open: Dict[Tuple[str, str], dict] = {}
        self.dropped = 0  # how many looked like a code or a secret, since the app started

    def waiting(self) -> int:
        return sum(episode["count"] for episode in self.open.values())

    def _ends(self, episode: dict, at: float) -> bool:
        return (at - episode["last"] > self.gap or at - episode["start"] > MAX_SPAN_HOURS * 3600
                or episode["count"] >= MAX_COUNT)

    def add(self, rows: Iterable[dict], apps: Dict[str, bool], texts: bool, rules: List[dict], now: float,
            display: Callable[[str], Optional[str]] = lambda app_id: None) -> List[dict]:
        """The notifications of one look; returns the episodes that ended, oldest first."""
        from .projects import label_for

        closed: List[dict] = []
        for row in rows:
            said = parse(row.get("payload"))
            if not said or not said["lines"]:
                continue
            app, category = name_of(row.get("app_id") or "", said["attribution"], display)
            if not chosen(app, category, apps):
                continue
            lines = said["lines"]
            title = clean(lines[0], MAX_TITLE) if len(lines) > 1 else None
            body = clean(" — ".join(lines[1:] if len(lines) > 1 else lines), MAX_TEXT)
            if body is None:
                continue
            if looks_secret(f"{title or ''}\n{body}"):
                self.dropped += 1
                continue
            at = row.get("at")
            at = now if not isinstance(at, (int, float)) else min(max(float(at), now - MAX_AGE_SECONDS + 3600), now)
            key = (app, title or "")
            episode = self.open.get(key)
            if episode is not None and self._ends(episode, at):
                closed.append(self.open.pop(key))
                episode = None
            if episode is None:
                episode = self.open[key] = {"app": app, "category": category, "title": title, "label": None,
                                            "start": at, "last": at, "count": 0, "texts": [], "seen": []}
            if body in episode["seen"]:  # the same toast again (an app that replaces its own): once
                continue
            episode["seen"] = (episode["seen"] + [body])[-50:]
            episode["count"] += 1
            episode["last"] = max(episode["last"], at)
            episode["label"] = episode["label"] or label_for(title, rules)
            if texts and len(episode["texts"]) < MAX_TEXTS:
                episode["texts"].append(body)
        for key in [key for key, episode in self.open.items() if now - episode["last"] > self.gap]:
            closed.append(self.open.pop(key))
        return sorted(closed, key=lambda episode: episode["start"])

    def close(self) -> List[dict]:
        """Every open episode ends now (a pause, the app closing): each goes as it is."""
        closed, self.open = sorted(self.open.values(), key=lambda episode: episode["start"]), {}
        return closed


def events(episode: dict, device_id: str, zone=None) -> List[dict]:
    payload = {"app": episode["app"], "category": episode["category"], "count": episode["count"]}
    if episode.get("title"):
        payload["title"] = episode["title"]
    if episode.get("texts"):
        payload["texts"] = list(episode["texts"])
    if episode.get("label"):
        payload["label"] = episode["label"]
    return [episode_event(CAPABILITY, episode["start"], episode["last"], payload, device_id, zone)]


def apps_seen(found: List[Tuple[str, bool]], kept: Dict[str, bool],
              display: Callable[[str], Optional[str]] = lambda app_id: None) -> List[Tuple[str, str]]:
    """The apps the person can choose from: those with something in the notification centre now, every app of messages,
    mail or calendar Windows knows, and those already chosen; by name, each once."""
    names: Dict[str, str] = {}
    for app_id, has in found:
        name, category = name_of(app_id, None, display)
        if has or category in COMMUNICATION:
            names.setdefault(name, category)
    for name in kept:
        names.setdefault(name, name_of(name)[1])
    order = {category: index for index, category in enumerate(CATEGORIES)}
    return sorted(names.items(), key=lambda item: (order.get(item[1], len(order)), item[0].casefold()))
