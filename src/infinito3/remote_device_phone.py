"""The iPhone's notifications, one at a time, as a shortcut of the person's sends them (phone.notifications).

iOS 27 lets a person run a shortcut of theirs when a notification of an app they choose arrives (the Shortcuts
automation «When I receive a notification from…»). That shortcut sends this server one event per notification through
the Device API (remote_device_api.py), signed with a send key the person made on their Apps page (SEND_GRANT there):
the app's name, the notification's title (the chat, the sender), its subtitle and, if the person wants it, its text.

A shortcut cannot sum notifications up as INFINITO Desktop does on the PC, so the server does: the notifications of
one device, one app and one title that come less than GAP_SECONDS apart join into one episode, kept sealed with the
memory's key in the devices' registry (devices.sealed) while it is open. It becomes one memory, in the words the
server writes for the PC's notifications (remote_device_pc.notifications_sentence) but said of the phone, when it
closes: when that device's next notification comes after the gap, when the episode has lasted SPAN_SECONDS, or when it
holds MAX_COUNT. The server cannot close one on its own, because it only holds the memory's key while a device or the
person is signed in: the last episode of the day is written with the device's next notification.

A notification that looks like a code or a secret is dropped whole when it arrives, and never kept, as on the PC: the
memory's own filter would otherwise refuse the whole episode it joined. looks_secret is the same test as INFINITO
Desktop's (desktop/infinito_desktop/sensors/notifications.py), and a test keeps the two the same. When an episode
closes, its notifications are looked at again together (said_together): if they give away a code or a secret between
them, or the memory refuses their words, the memory keeps who, how many and when, without what they said
(remote_device_api._episode_memory).

What iOS really gives a shortcut (whether WhatsApp can be chosen, what the title and the subtitle hold, whether it runs
with the iPhone locked) is still to be checked on the iPhone: phase N0 of docs/INFINITO_IPHONE_RECOLECTOR_DOSSIER_2026-12-02.md.
"""
import hashlib
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

from . import remote_device_pc

# (proposal, dossier N1) As INFINITO Desktop joins the PC's (GAP_MINUTES, MAX_SPAN_HOURS, MAX_COUNT there).
GAP_SECONDS = 15 * 60
SPAN_SECONDS = 12 * 3600
MAX_COUNT = 200
# The open episodes one device may have at once: one more closes the one quiet the longest.
MAX_OPEN = 40
MAX_TEXTS = remote_device_pc.MAX_NOTIFICATION_TEXTS
MAX_TEXT = remote_device_pc.MAX_NOTIFICATION_TEXT
MAX_TITLE = remote_device_pc.MAX_TITLE
# A shortcut sends the notification as iOS gives it, and has no easy way to cut it: a longer text or title is cut here,
# never refused. Anything longer than this is not a notification.
MAX_FIELD = 4000

HELP = (f"a phone.notifications event is one notification: its app (a name, up to {remote_device_pc.MAX_APP} "
        f"characters of letters, digits, spaces and . & + ' ( ) -), and it may say a category (one of "
        f"{', '.join(remote_device_pc.NOTIFICATION_CATEGORIES)}; message if it says none), a title, a subtitle and a "
        f"text (up to {MAX_FIELD} characters each)")

# A verification code, a PIN or a password in a notification: the words, and something shaped like a code near them.
# The same as INFINITO Desktop's (desktop/infinito_desktop/sensors/notifications.py).
CODE_WORDS = re.compile(
    r"\b(?:c[oó]digo|code|otp|2fa|mfa|verificaci[oó]n|verification|verify|verifica|confirmaci[oó]n|confirmation|"
    r"contrase(?:ñ|n)a|password|passcode|clave|pin|token|autenticaci[oó]n|authentication|seguridad|security|acceso|"
    r"access|login|log in|sign in|inicio de sesi[oó]n)\b", re.I)
CODE = re.compile(r"(?<![\w.,:/-])(?:[A-Za-z]{1,3}-)?\d(?:[ -]?\d){3,7}(?![\w.,:/-])")
MIXED = re.compile(r"(?<![\w-])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,10}(?![\w-])")
YEAR = re.compile(r"(?:19|20)\d{2}")


def looks_secret(text: str) -> bool:
    """What the memory would refuse, or a verification code: such a notification is dropped whole."""
    from .safety import SafetyLevel, SensitiveInformationFilter

    if SensitiveInformationFilter().inspect(text).level == SafetyLevel.FORBIDDEN:
        return True
    if not CODE_WORDS.search(text):
        return False
    codes = [found.group(0) for found in CODE.finditer(text)]
    return any(not YEAR.fullmatch(code) for code in codes) or bool(MIXED.search(text))


def _cut(value, most: int) -> Optional[str]:
    """One line, cleaned as the PC's, and cut to its length with an ellipsis; None when there is nothing left."""
    if not isinstance(value, str) or len(value) > MAX_FIELD:
        return None
    line = remote_device_pc.clean_line(value)
    if not line:
        return None
    return line if len(line) <= most else line[:most - 1].rstrip() + "…"


def read_notification(payload: dict, begin: datetime, end: datetime) -> Optional[Dict[str, object]]:
    """The app, category, title and text of one notification, or None if they are not ones the server takes.

    The title is the chat or the sender; a subtitle (a group's member, an email's subject) goes before the text, so
    a group's messages stay one episode. The PC's reader checks the rest, as for one notification of the PC."""
    for field in ("title", "subtitle", "text"):
        if payload.get(field) is not None and (not isinstance(payload[field], str) or len(payload[field]) > MAX_FIELD):
            return None
    title = _cut(payload.get("title"), MAX_TITLE)
    subtitle = _cut(payload.get("subtitle"), MAX_TITLE)
    body = _cut(payload.get("text"), MAX_TEXT)
    text = f"{subtitle}: {body}" if subtitle and body else (body or subtitle)
    one = {"app": payload.get("app"), "category": payload.get("category", "message"), "count": 1,
           "texts": [_cut(text, MAX_TEXT)] if text else []}
    if title:
        one["title"] = title
    found = remote_device_pc.read_notifications(one, begin, end)
    if not found:
        return None
    return {"app": found["app"], "category": found["category"], "title": found["title"],
            "text": found["texts"][0] if found["texts"] else None}


def said(found: Dict[str, object]) -> str:
    """Everything a notification says, as looks_secret reads it."""
    return " ".join(str(part) for part in (found.get("title"), found.get("text")) if part)


def said_together(episode: Dict[str, object]) -> str:
    """Everything an episode's notifications say, one after another, as looks_secret reads it when the episode closes:
    a code may come in the notification after its words, and a password in the one after «contraseña:»."""
    return " ".join(str(part) for part in [episode.get("title"), *(episode.get("texts") or [])] if part)


def group(found: Dict[str, object]) -> str:
    """The episode a notification joins: its app and its title."""
    return hashlib.sha256(f"{found['app']}\n{found.get('title') or ''}".encode("utf-8")).hexdigest()[:16]


def add(episodes: Dict[str, dict], found: Dict[str, object], at: float, offset: int, key: str) -> str:
    """Puts one notification in its open episode, or opens one: the episode's key is its first event's."""
    name = group(found)
    episode = episodes.get(name)
    if episode is None:
        episode = episodes[name] = {"app": found["app"], "category": found["category"], "title": found.get("title"),
                                    "first": at, "last": at, "count": 0, "texts": [], "offset": offset, "key": key}
    episode["count"] += 1
    episode["first"], episode["last"] = min(episode["first"], at), max(episode["last"], at)
    episode["offset"] = offset
    if found.get("text") and len(episode["texts"]) < MAX_TEXTS:
        episode["texts"].append(found["text"])
    return name


def due(episodes: Dict[str, dict], at: float) -> List[str]:
    """The open episodes that end when a notification arrives at this moment (the phone's time): quiet for the gap
    before it, as long as the span, or full."""
    return [name for name, episode in episodes.items()
            if at - episode["last"] >= GAP_SECONDS or episode["last"] - episode["first"] >= SPAN_SECONDS
            or episode["count"] >= MAX_COUNT]


def crowded(episodes: Dict[str, dict], keep: str) -> List[str]:
    """When a device has more than MAX_OPEN episodes open, the ones quiet the longest end, never the one just added."""
    others = sorted((episode["last"], name) for name, episode in episodes.items() if name != keep)
    return [name for _, name in others[:max(0, len(episodes) - MAX_OPEN)]]


def sentence(lang: str, episode: dict) -> str:
    """The words of the memory of one episode: the PC's notifications', said of the phone."""
    begin = datetime.fromtimestamp(float(episode["first"]), timezone.utc)
    end = datetime.fromtimestamp(float(episode["last"]), timezone.utc)
    found = {"app": episode["app"], "category": episode["category"], "count": int(episode["count"]),
             "title": episode.get("title"), "texts": list(episode.get("texts") or []), "label": None}
    return remote_device_pc.notifications_sentence(lang, found, begin, end, int(episode["offset"]), device="phone")
