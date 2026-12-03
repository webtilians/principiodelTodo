"""The PC as a sense: what INFINITO Desktop measures on the person's PC, read and put into words by this server.

The PC app (desktop/) sends, through the Device API (remote_device_api.py), episodes it has already summed up on the
PC: never a window title, a path, a process name or a single CPU sample, only what the episode was. The server checks
each one here and writes the words of the memory itself, as the devices page does for the phone (remote_devices.py),
so a device cannot put any other words in the memory this way.

- pc.activity: for how many minutes the PC was in use between two times, from how long it went without a key or the
  mouse (GetLastInputInfo, which says when, never what). It may carry a label: the name of a project, from the rules
  the person writes in the app («a title with principiodelTodo is INFINITO»), matched on the PC. The label is a name,
  not free text: a few words of letters, digits and - _ . & +, and the memory keeps it as the memory's project.
- pc.resources: how much of its CPU, its RAM and, when it has one the app can read, its GPU the PC used on average
  between two times, in whole percent.
- pc.notifications: the notifications that reached the PC from one app and one conversation (a WhatsApp chat, an
  email sender) between two times: the app's name, what kind of app it is (message, mail, calendar, system, other),
  how many, the conversation's title and, if the person wants them, up to MAX_NOTIFICATION_TEXTS of their texts. The
  PC chose the apps with the person, dropped on the PC whatever looked like a code or a secret, and summed them up; the
  server writes the words, quoting what the notifications said as theirs, «between these marks», never as the
  person's own.

All are observed: the PC measured them. Which of them a device sends is the person's choice, one switch each in the
app and one capability each in its sign-in, and the person can switch any of them off on their Apps page.
"""
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from .remote_devices import _lasting

# An episode is at least a minute and at most a day long: the app sums its own minutes up before it sends them.
MIN_SECONDS = 60
MAX_SECONDS = 24 * 3600
MAX_LABEL = 40
MAX_LABEL_WORDS = 4
LABEL = re.compile(r"\w[\w.&+-]*(?: [\w.&+-]+)*")

# pc.notifications: what one episode may carry, small enough that its sentence always fits a memory (MAX_STATEMENT).
NOTIFICATION_CATEGORIES = ("message", "mail", "calendar", "system", "other")
MAX_APP = 40
MAX_TITLE = 80
MAX_NOTIFICATION_TEXT = 240
MAX_NOTIFICATION_TEXTS = 6
MAX_NOTIFICATIONS = 500
APP = re.compile(r"\w[\w .&+'()-]*")

HELP = {
    "pc.activity": f"a pc.activity episode lasts 1 minute to 24 hours, says its minutes in use (a whole number, at most "
                   f"its length) and may name a label: a project's name, up to {MAX_LABEL_WORDS} words and {MAX_LABEL} "
                   f"characters of letters, digits and - _ . & +",
    "pc.resources": "a pc.resources episode lasts 1 minute to 24 hours and says the average cpu and ram used, and gpu "
                    "if the PC has one, each a whole percent from 0 to 100",
    "pc.notifications": f"a pc.notifications episode lasts up to 24 hours and says its app (a name, up to {MAX_APP} "
                        f"characters of letters, digits, spaces and . & + ' ( ) -), its category (one of "
                        f"{', '.join(NOTIFICATION_CATEGORIES)}) and how many notifications (1 to {MAX_NOTIFICATIONS}); "
                        f"it may say a title (up to {MAX_TITLE} characters), up to {MAX_NOTIFICATION_TEXTS} texts (up "
                        f"to {MAX_NOTIFICATION_TEXT} characters each, no more than the notifications) and a label (a "
                        f"project's name)",
}


def _length_ok(begin: datetime, end: datetime) -> bool:
    return MIN_SECONDS <= (end - begin).total_seconds() <= MAX_SECONDS


def _percent(value) -> Optional[int]:
    """A whole percent from 0 to 100, or None. A true or false is not a number here."""
    if type(value) is not int or not 0 <= value <= 100:
        return None
    return value


def read_label(value) -> Tuple[bool, Optional[str]]:
    """(True, None) when there is no label, (True, label) for a good one and (False, None) for a wrong one."""
    if value is None:
        return True, None
    if not isinstance(value, str):
        return False, None
    label = " ".join(value.split())
    if not label or len(label) > MAX_LABEL or len(label.split()) > MAX_LABEL_WORDS or not LABEL.fullmatch(label):
        return False, None
    return True, label


def read_activity(payload: dict, begin: datetime, end: datetime) -> Optional[Dict[str, object]]:
    """The minutes in use and the label of a pc.activity episode, or None if they are not ones the server takes."""
    if not _length_ok(begin, end):
        return None
    minutes = payload.get("minutes")
    if type(minutes) is not int or not 1 <= minutes <= math.ceil((end - begin).total_seconds() / 60):
        return None
    good, label = read_label(payload.get("label"))
    if not good:
        return None
    return {"minutes": minutes, "label": label}


def read_resources(payload: dict, begin: datetime, end: datetime) -> Optional[Dict[str, Optional[int]]]:
    """The average use of the CPU, the RAM and the GPU (None when the PC sent none) of a pc.resources episode."""
    if not _length_ok(begin, end):
        return None
    cpu, ram = _percent(payload.get("cpu")), _percent(payload.get("ram"))
    gpu = payload.get("gpu")
    if cpu is None or ram is None or (gpu is not None and _percent(gpu) is None):
        return None
    return {"cpu": cpu, "ram": ram, "gpu": gpu}


def _local(moment: datetime, offset: int) -> datetime:
    """The time the person saw on the PC (offset: minutes behind UTC, as the devices page has it)."""
    return moment.astimezone(timezone.utc).replace(tzinfo=None) - timedelta(minutes=offset)


def between(lang: str, begin: datetime, end: datetime, offset: int) -> str:
    """When an episode was, to the minute, with each day only once."""
    start, stop = _local(begin, offset), _local(end, offset)
    if lang == "es":
        if start.date() == stop.date():
            return f"el {start:%d/%m/%Y} entre las {start:%H:%M} y las {stop:%H:%M}"
        return f"entre las {start:%H:%M} del {start:%d/%m/%Y} y las {stop:%H:%M} del {stop:%d/%m/%Y}"
    if start.date() == stop.date():
        return f"on {start:%Y-%m-%d} between {start:%H:%M} and {stop:%H:%M}"
    return f"between {start:%H:%M} on {start:%Y-%m-%d} and {stop:%H:%M} on {stop:%Y-%m-%d}"


def activity_sentence(lang: str, found: Dict[str, object], begin: datetime, end: datetime, offset: int) -> str:
    """The words of the memory of a pc.activity episode, written here and never taken from the device."""
    lasted, label = _lasting(lang, int(found["minutes"]) * 60), found.get("label")
    when = between(lang, begin, end, offset)
    if lang == "es":
        on = f" con el proyecto {label} en primer plano" if label else ""
        return f"Mi PC estuvo en uso {lasted}{on}, {when}."
    on = f" with the project {label} in the foreground" if label else ""
    return f"My PC was in use for {lasted}{on}, {when}."


def resources_sentence(lang: str, found: Dict[str, Optional[int]], begin: datetime, end: datetime, offset: int) -> str:
    """The words of the memory of a pc.resources episode."""
    when = between(lang, begin, end, offset)
    parts = [("CPU", found["cpu"]), ("RAM", found["ram"])] + ([("GPU", found["gpu"])] if found["gpu"] is not None
                                                              else [])
    if lang == "es":
        used = [f"el {value} % de la {name}" for name, value in parts]
        joined = used[0] if len(used) == 1 else ", ".join(used[:-1]) + " y " + used[-1]
        return f"Mi PC usó de media {joined}, {when}."
    used = [f"{value}% of its {name}" for name, value in parts]
    joined = ", ".join(used[:-1]) + " and " + used[-1]
    return f"My PC used on average {joined}, {when}."


# The quotes a memory's words put around what a notification said: « » in Spanish, “ ” in English, and their kin.
QUOTES = "«»“”„‟‹›"


def clean_line(value: str) -> str:
    """One line of what a notification said, as the memory may quote it: every space a plain one, no control or
    invisible characters, and none of the QUOTES (each becomes a plain "), so what it says never closes the quote that
    holds it, in either language. The PC cleans with this same function before it sends, and the server cleans again
    whatever arrives."""
    kept = []
    for char in value:
        category = unicodedata.category(char)
        if char.isspace() or category.startswith("Z"):
            kept.append(" ")
        elif category.startswith("C"):
            continue
        else:
            kept.append('"' if char in QUOTES else char)
    return " ".join("".join(kept).split())


def _line(value, most: int) -> Optional[str]:
    if not isinstance(value, str):
        return None
    line = clean_line(value)
    return line if line and len(line) <= most else None


def read_notifications(payload: dict, begin: datetime, end: datetime) -> Optional[Dict[str, object]]:
    """The app, category, count, title, texts and label of a pc.notifications episode, or None if they are not ones
    the server takes. One notification is an episode of no length: it begins and ends when it arrived."""
    if not 0 <= (end - begin).total_seconds() <= MAX_SECONDS:
        return None
    app = _line(payload.get("app"), MAX_APP)
    if app is None or not APP.fullmatch(app):
        return None
    category, count = payload.get("category"), payload.get("count")
    if category not in NOTIFICATION_CATEGORIES:
        return None
    if type(count) is not int or not 1 <= count <= MAX_NOTIFICATIONS:
        return None
    title = None
    if payload.get("title") is not None:
        title = _line(payload["title"], MAX_TITLE)
        if title is None:
            return None
    texts = payload.get("texts", [])
    if not isinstance(texts, list) or len(texts) > min(count, MAX_NOTIFICATION_TEXTS):
        return None
    lines = [_line(text, MAX_NOTIFICATION_TEXT) for text in texts]
    if any(line is None for line in lines):
        return None
    good, label = read_label(payload.get("label"))
    if not good:
        return None
    return {"app": app, "category": category, "count": count, "title": title, "texts": lines, "label": label}


NOUNS = {
    "es": {"message": ("un mensaje", "mensajes"), "mail": ("un correo", "correos"),
           "calendar": ("un aviso de calendario", "avisos de calendario"), "system": ("un aviso", "avisos"),
           "other": ("una notificación", "notificaciones")},
    "en": {"message": ("a message", "messages"), "mail": ("an email", "emails"),
           "calendar": ("a calendar reminder", "calendar reminders"), "system": ("a notice", "notices"),
           "other": ("a notification", "notifications")},
}


def _at_or_between(lang: str, begin: datetime, end: datetime, offset: int) -> str:
    start, stop = _local(begin, offset), _local(end, offset)
    if (start.date(), start.hour, start.minute) == (stop.date(), stop.hour, stop.minute):
        return f"el {start:%d/%m/%Y} a las {start:%H:%M}" if lang == "es" else f"on {start:%Y-%m-%d} at {start:%H:%M}"
    return between(lang, begin, end, offset)


WHOSE = {"es": {"pc": "Mi PC", "phone": "Mi teléfono"}, "en": {"pc": "My PC", "phone": "My phone"}}


def notifications_sentence(lang: str, found: Dict[str, object], begin: datetime, end: datetime, offset: int,
                           device: str = "pc") -> str:
    """The words of the memory of a pc.notifications episode, or of the phone's (remote_device_phone.py). What the
    notifications said is quoted as theirs."""
    one, many = NOUNS[lang][str(found["category"])]
    count, title, label = int(found["count"]), found.get("title"), found.get("label")
    what = one if count == 1 else f"{count} {many}"
    open_, close = ("«", "»") if lang == "es" else ("“", "”")
    quoted: List[str] = [f"{open_}{text}{close}" for text in found.get("texts") or []]
    rest = count - len(quoted)
    and_ = " y " if lang == "es" else " and "
    if quoted and rest:
        said = ": " + ", ".join(quoted) + (f" y {rest} más" if lang == "es" else f" and {rest} more")
    elif quoted:
        said = ": " + (quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + and_ + quoted[-1])
    else:
        said = ""
    when = _at_or_between(lang, begin, end, offset)
    if lang == "es":
        who = f" de «{title}»" if title else ""
        project = f", del proyecto {label}" if label else ""
        return f"{WHOSE['es'][device]} recibió {what} de {found['app']}{who}{project}, {when}{said}."
    who = f" from “{title}”" if title else ""
    project = f", for the project {label}" if label else ""
    return f"{WHOSE['en'][device]} received {what} on {found['app']}{who}{project}, {when}{said}."


def read(lang: str, capability: str, payload: dict, begin: datetime, end: datetime,
         offset: int) -> Tuple[Optional[str], Optional[str]]:
    """The words of the memory of a PC episode and its project, or (None, None) if the server cannot read it."""
    if capability == "pc.activity":
        found = read_activity(payload, begin, end)
        return (activity_sentence(lang, found, begin, end, offset), found["label"]) if found else (None, None)
    if capability == "pc.resources":
        found = read_resources(payload, begin, end)
        return (resources_sentence(lang, found, begin, end, offset), None) if found else (None, None)
    if capability == "pc.notifications":
        found = read_notifications(payload, begin, end)
        return (notifications_sentence(lang, found, begin, end, offset), found["label"]) if found else (None, None)
    return None, None
