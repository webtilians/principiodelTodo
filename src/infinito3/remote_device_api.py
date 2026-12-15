"""INFINITO Device API v1: one way for every device to tell the memory what it saw.

A phone app, the PC app, a watch or a house sends its events to POST /api/devices/v1/events, with its own sign-in
(OAuth, as every app). The server checks each event, writes the words of the memory itself with the readers and the
sentences of the devices page (remote_devices.py) and of the PC (remote_device_pc.py), and keeps one memory per episode,
at the same pace as that page.

A device asks, when it registers and when the person signs it in, for the device scope (SCOPE) and for one scope per
capability it has: CAPABILITY_PREFIX and its name, such as infinito:device:phone.motion. The sign-in page says what it
will be able to add. A token with a device scope opens only this route and never /mcp (remote.py), so it cannot read,
forget or reach the vault, whatever the app's level. Its capabilities are the ones it signed in with, and a refresh
cannot add any (the MCP SDK refuses a scope the first sign-in did not give); the person can switch each one off on their
Apps page.

Each event carries its own event_id. One already accepted is answered as it was and never saved twice, so a device can
send again whatever it is not sure arrived: the event's key goes into the memory it makes, in the same sealed write, so
not even a failure between that write and the registry's makes a second one. A position (phone.place) is keyed by
what it observed instead, the instant and the place: asked for twice within a minute, iOS answers the second request
with the position it already had, and that same observation under a new event_id is the memory already made, not a
second one (_place_key). A sign-in is one device: the first event it has accepted binds its device_id, and another
id with that sign-in is refused. Each device keeps its own route, apart from the others' and from the devices page's.
The event says when it happened (observed_from, observed_to), and whether
the device measured it (observed) or the person said it (declared); the memory's own creation time is when it arrived.
Reviewed photo text and notes pass through the memory's secret filter like any other input. An event is
data: nothing in it makes the server do anything else.

What the server keeps of each device (when it was last heard from, what the person switched off) and the ids it has
seen are sealed with the memory's key in their own file, devices.sealed, out of the backups like the route: a restore
signs every app out (remote_backup.py), so every device signs in again. The phone's notifications that have not yet
become a memory wait there too, sealed (remote_device_phone.py).

Apple Health (phone.health) is the one capability whose events are not memories one by one: its samples are kept
sealed per device and day beside the memory, which gets one summary a day (remote_device_health.py).

A shortcut of iOS cannot sign in with OAuth and keep refreshing its sign-in, as an app does. For it, the person makes
a send key on their Apps page (send_key): a device of its own, with only the capabilities in SENDS, whose key opens
this route and nothing else, not /mcp and not a sign-in (the OAuth server does not know its client, remote_accounts.py
get_client), wraps the memory's key as a token does, lasts SEND_SECONDS and goes when the person disconnects it.
"""
import base64
import binascii
import functools
import hashlib
import html
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import (remote_device_chat, remote_device_health, remote_device_pc, remote_device_phone, remote_devices,
               remote_locks, remote_photos)

SCOPE = "infinito:device"
CAPABILITY_PREFIX = SCOPE + ":"
PATH = "/api/devices/v1/events"
VERSION = 1
ORIGINS = ("observed", "declared", "inferred")
# What each capability may send: its types, and the one origin its events have. A device may declare others (pc.power,
# a watch's pulse...): until this server knows them, their events are refused, and the Apps page says so. The PC's are
# read in remote_device_pc.py.
CAPABILITIES: Dict[str, Dict[str, object]] = {
    "phone.photos": {"types": ("completed",), "origin": "observed"},
    "phone.visual": {"types": ("completed",), "origin": "observed"},
    "phone.visual.request": {"types": (), "origin": "observed"},  # dedicated ephemeral route, never an event
    "phone.motion": {"types": ("episode",), "origin": "observed"},
    "phone.place": {"types": ("place",), "origin": "observed"},
    "phone.visit": {"types": ("completed",), "origin": "observed"},
    "phone.track": {"types": ("start", "point", "end", "completed"), "origin": "observed"},
    "note": {"types": ("text",), "origin": "declared"},
    "pc.activity": {"types": ("episode",), "origin": "observed"},
    "pc.resources": {"types": ("episode",), "origin": "observed"},
    "pc.notifications": {"types": ("episode",), "origin": "observed"},
    # One notification at a time, as a shortcut sends it: the server joins them into episodes (remote_device_phone.py).
    "phone.notifications": {"types": ("notification",), "origin": "observed"},
    # The messages of one conversation of a messaging channel (WhatsApp first) that OpenClaw saw on the person's PC,
    # joined there into an episode (OC-02: openclaw_inbox.py, remote_device_chat.py).
    "chat.messages": {"types": ("episode",), "origin": "observed"},
    # Apple Health, every sample, kept sealed per day apart from the memory, which gets one summary a day
    # (remote_device_health.py, HEALTH-8).
    "phone.health": {"types": remote_device_health.TYPES, "origin": "observed"},
}
# A send key: what a shortcut uses in place of a sign-in. (proposal, dossier N1: a year, and the person disconnects it)
SEND_GRANT = "device-send-v1"
SEND_SECONDS = 365 * 86400
SENDS = ("phone.notifications",)
SHORTCUTS = "shortcuts-"  # the start of a send key's client id: the OAuth server never knows such a client
MAX_SHORTCUTS_NAME = 60
# The send keys one memory may hold at once: one per iPhone, and room to make a new one before disconnecting the old.
MAX_SEND_KEYS = 5
# The Apps page's form to make one carries a fresh value of its own, kept with the key: the same form sent again (the
# page reloaded) makes no second key.
ONCE = re.compile(r"[0-9a-f]{32}")
NAME = re.compile(r"[a-z][a-z0-9_.]{0,39}")
ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
REMEMBERED = re.compile(r"Remembered as (\S+?)\.")
ALREADY = re.compile(r"Already remembered as (\S+?)\.")
FILE = "devices.sealed"
MAGIC = b"DEV1"
# An event id is kept this long, sealed, so a device that sends it again is answered as before. (proposal, dossier §5.4)
SEEN_SECONDS = 30 * 86400
MAX_SEEN = 20_000
MAX_BODY = 16 * 1024
MAX_PREVIEW = 128 * 1024
MAX_VISUAL_BODY = 192 * 1024
# GPS-2A: a bounded, completed sampled trip, submitted as one event rather than hundreds of
# independent point requests. The existing streaming protocol remains unchanged.
MAX_TRIP_SAMPLES = 120
MAX_COMPLETED_TRIP_SECONDS = 2 * 3600
MAX_TRIP_SAMPLE_ACCURACY = 100
MIN_TRIP_SAMPLE_GAP = 2
# An event that happened longer ago than this is not taken: a device's queue keeps a week at most. A route point, a day,
# which is all the route keeps (remote_devices.TRACK_SECONDS).
MAX_AGE_SECONDS = 7 * 86400
# How far ahead of the server's clock a device's clock may be.
SKEW_SECONDS = 300
# A route point says the device is alive, but its last activity is written at most once a minute.
LAST_SEEN_STEP = 60
DEFAULT_DEVICE = "INFINITO device"
# The project a note may name, as the person types it in the app (INFINITO Desktop's quick capture).
MAX_PROJECT = 80

TEXT = {
    "es": {
        "asking_device": "Te lo pide: <b>{who}</b>, un dispositivo. Al entrar, podrá añadir a tu memoria {what}. "
                         "No podrá leerla, borrar nada ni abrir tu bóveda.",
        "device_nothing": "nada todavía",
        "device_and": " y ",
        "device_caps": {"phone.motion": "lo que sienta al moverse", "phone.place": "dónde está, cuando se lo pidas",
                        "phone.track": "tus trayectos con el GPS encendido",
                        "phone.visit": "las visitas a lugares que detecte si activas esa función",
                        "note": "las notas que le escribas o le dictes",
                        "pc.activity": "cuánto tiempo usas el PC y, si pones reglas, en qué proyecto",
                        "pc.resources": "cuánto usa el PC de su CPU, su RAM y su gráfica",
                        "pc.notifications": "las notificaciones que lleguen al PC de las apps que elijas: de quién, "
                                            "cuántas y, si quieres, qué dicen",
                        "phone.notifications": "las notificaciones que lleguen al iPhone de las apps a las que pongas "
                                               "un atajo: de quién, cuántas y, si el atajo lo manda, qué dicen",
                        "phone.photos": "metadatos de fotos y, si los eliges, coordenadas, texto y etiquetas",
                        "phone.visual": "copias JPEG de fotos elegidas explícitamente, visibles por tus apps autorizadas",
                        "phone.visual.request": "copias temporales de fotos bajo demanda, solo si activas esa función",
                        "phone.health": "todos los datos de Apple Salud que le permitas leer, con un resumen cada día",
                        "chat.messages": "los mensajes de tus chats que vea OpenClaw en tu PC (WhatsApp primero): "
                                         "con quién, cuántos recibiste y enviaste y, si lo eliges, qué dicen"},
        "device_what": {"phone.motion": "sensores de movimiento", "phone.place": "ubicación", "phone.track": "GPS",
                        "phone.visit": "visitas detectadas por el sistema",
                        "note": "nota", "pc.activity": "actividad del PC", "pc.resources": "recursos del PC",
                        "pc.notifications": "notificaciones del PC", "phone.notifications": "notificaciones del iPhone",
                        "phone.photos": "fototeca del iPhone",
                        "phone.visual": "fototeca del iPhone (copia visual)",
                        "phone.health": "Apple Salud", "chat.messages": "chats vistos por OpenClaw"},
        "shortcuts_title": "Atajos del iPhone",
        "shortcuts_about": "Con iOS 27, un atajo tuyo puede mandar a tu memoria las notificaciones de las apps que "
                           "elijas, sin el PC. Para eso necesita una clave de envío: solo sirve para añadir esas "
                           "notificaciones, nunca para leer tu memoria, y la quitas con Desconectar.",
        "shortcuts_name": "Nombre",
        "shortcuts_default": "Atajos del iPhone",
        "shortcuts_create": "Crear una clave de envío",
        "shortcuts_created": "Esta es la clave de envío de «{name}». Cópiala ahora: no se vuelve a enseñar. Va en tu "
                             "atajo, en «Obtener contenido de URL», con el método POST, a esta dirección:",
        "shortcuts_header": "y con esta cabecera:",
        "shortcuts_keep": "Quien tenga esta clave puede añadir notificaciones a tu memoria hasta el {day}, pero no "
                          "leerla. Si la pierdes o compartes el atajo, desconéctala aquí y crea otra.",
        "shortcuts_made": "Esa clave de envío ya se creó y no se vuelve a enseñar. Si no la copiaste, desconéctala "
                          "aquí y crea otra.",
        "shortcuts_too_many": "Ya tienes {n} claves de envío. Desconecta una antes de crear otra.",
        "device_observed": "observado por {device} ({what})",
        "device_declared": "dicho por la persona en {device} ({what})",
        "apps_device": "Dispositivo: solo añade a tu memoria lo que mide o lo que le dices, y nunca la lee.",
        "apps_device_last": "última actividad: {when}",
        "apps_device_never": "aún no ha enviado nada",
        "apps_device_caps": "Qué puede enviar",
        "apps_device_unknown": "este servidor aún no la conoce",
        "apps_device_disconnected": "Desconectado. Si vuelve a conectarse, te pedirá otra vez permiso para lo que "
                                    "envía.",
    },
    "en": {
        "asking_device": "Asked by: <b>{who}</b>, a device. Once you sign in, it can add to your memory {what}. It "
                         "cannot read it, forget anything or open your vault.",
        "device_nothing": "nothing yet",
        "device_and": " and ",
        "device_caps": {"phone.motion": "what it feels when it moves", "phone.place": "where it is, when you ask",
                        "phone.track": "your trips with the GPS on",
                        "phone.visit": "visits to places detected if you enable that feature", "note": "the notes you type or tell it",
                        "pc.activity": "how long you use the PC and, if you write rules, on which project",
                        "pc.resources": "how much of its CPU, RAM and GPU the PC uses",
                        "pc.notifications": "the notifications that reach the PC from the apps you choose: from "
                                            "whom, how many and, if you want, what they say",
                        "phone.notifications": "the notifications that reach the iPhone from the apps you give a "
                                               "shortcut: from whom, how many and, if the shortcut sends it, what "
                                               "they say",
                        "phone.photos": "photo metadata and, when selected, coordinates, text and labels",
                        "phone.visual": "JPEG copies of explicitly chosen photos, visible to your authorized apps",
                        "phone.visual.request": "temporary photos on demand, only if you enable that feature",
                        "phone.health": "all the Apple Health data you let it read, with a summary each day",
                        "chat.messages": "the messages of your chats that OpenClaw sees on your PC (WhatsApp "
                                         "first): with whom, how many you received and sent and, if you choose, what "
                                         "they say"},
        "device_what": {"phone.motion": "motion sensors", "phone.place": "location", "phone.track": "GPS",
                        "phone.visit": "system-detected visits",
                        "note": "note", "pc.activity": "PC activity", "pc.resources": "PC resources",
                        "pc.notifications": "PC notifications", "phone.notifications": "iPhone notifications",
                        "phone.photos": "iPhone photo library",
                        "phone.visual": "iPhone photo library (visual copy)",
                        "phone.health": "Apple Health", "chat.messages": "chats seen by OpenClaw"},
        "shortcuts_title": "iPhone shortcuts",
        "shortcuts_about": "With iOS 27, a shortcut of yours can send your memory the notifications of the apps you "
                           "choose, without the PC. It needs a send key for that: it only adds those notifications, "
                           "never reads your memory, and Disconnect takes it away.",
        "shortcuts_name": "Name",
        "shortcuts_default": "iPhone shortcuts",
        "shortcuts_create": "Make a send key",
        "shortcuts_created": "This is the send key of “{name}”. Copy it now: it is not shown again. It goes in your "
                             "shortcut, in “Get Contents of URL”, with the POST method, to this address:",
        "shortcuts_header": "and with this header:",
        "shortcuts_keep": "Whoever has this key can add notifications to your memory until {day}, but not read it. "
                          "If you lose it or share the shortcut, disconnect it here and make another.",
        "shortcuts_made": "That send key was already made and is not shown again. If you did not copy it, disconnect "
                          "it here and make another.",
        "shortcuts_too_many": "You already have {n} send keys. Disconnect one before making another.",
        "device_observed": "observed by {device} ({what})",
        "device_declared": "said by the person on {device} ({what})",
        "apps_device": "Device: it only adds to your memory what it measures or what you tell it, and never reads it.",
        "apps_device_last": "last activity: {when}",
        "apps_device_never": "has not sent anything yet",
        "apps_device_caps": "What it can send",
        "apps_device_unknown": "this server does not know it yet",
        "apps_device_disconnected": "Disconnected. If it connects again, it will ask you again for what it sends.",
    },
}


def _names(scopes) -> List[str]:
    return [scope for scope in (scopes or ()) if isinstance(scope, str)]


def is_device(scopes) -> bool:
    """Whether a sign-in is a device's: any device scope makes it one, even next to others, so asking for more never
    opens more."""
    return any(scope == SCOPE or scope.startswith(CAPABILITY_PREFIX) for scope in _names(scopes))


def capabilities(scopes) -> List[str]:
    """The capabilities a device signed in with, by name."""
    found = {scope[len(CAPABILITY_PREFIX):] for scope in _names(scopes) if scope.startswith(CAPABILITY_PREFIX)}
    return sorted(name for name in found if NAME.fullmatch(name))


def registered(client_scope: Optional[str]) -> Optional[List[str]]:
    """The device scopes an app registered with, for a sign-in that asks for no scope: without them it would get the
    whole memory's. None when it registered as a device of nothing."""
    device = [scope for scope in (client_scope or "").split() if scope == SCOPE or scope.startswith(CAPABILITY_PREFIX)]
    return device or None


def _joined(t: dict, items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + t["device_and"] + items[-1]


def asking(lang: str, who: str, caps: Sequence[str]) -> str:
    """What the sign-in page says when a device asks: who it is and what it will be able to add, in HTML."""
    t = TEXT[lang]
    named = [t["device_caps"].get(name, name) for name in caps]
    return t["asking_device"].format(who=html.escape(who), what=html.escape(_joined(t, named) if named else
                                                                             t["device_nothing"]))


def is_shortcuts(client_id: str) -> bool:
    """Whether a client is a send key's, which never signs in through OAuth."""
    return isinstance(client_id, str) and client_id.startswith(SHORTCUTS)


class KeyRefused(ValueError):
    """Why no send key was made: "made" (that form already made one) or "too_many" (MAX_SEND_KEYS live)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def send_key(grants, account: str, key: bytes, name: str, caps: Sequence[str] = SENDS, *, lang: str = "es",
             once: str = "") -> Tuple[str, str]:
    """A new device for the person's shortcuts, and its send key: (client id, key). Only the person makes one, signed
    in on their own page; the key is shown to them once and the server keeps only its hash (Grants).

    lang is the person's, from their page: the memories the key makes are written in it, whatever language the
    shortcut's requests say. once is the form's own value: the same form sent again makes no second key."""
    wanted = sorted({cap for cap in caps if cap in SENDS})
    if not wanted:
        raise ValueError(f"a send key is for {', '.join(SENDS)}")
    live = [app["client_id"] for app in grants.apps_of(account) if is_shortcuts(app["client_id"])]
    if once and any(_once_of(grants.client(client)) == once for client in live):
        raise KeyRefused("made")
    if len(live) >= MAX_SEND_KEYS:
        raise KeyRefused("too_many")
    named = "".join(char for char in str(name or "") if char.isprintable()).strip()[:MAX_SHORTCUTS_NAME]
    scopes = [SCOPE] + [CAPABILITY_PREFIX + cap for cap in wanted]
    client_id = SHORTCUTS + uuid.uuid4().hex
    grants.add_client(client_id, json.dumps({"client_name": named or TEXT["es"]["shortcuts_default"],
                                             "redirect_uris": [], "scope": " ".join(scopes),
                                             **({"once": once} if once else {})}))
    token = grants.issue(SEND_GRANT, client_id=client_id, seconds=SEND_SECONDS, account=account, key=key,
                         data={"scopes": scopes, "lang": lang if lang in TEXT else "es"})
    return client_id, token


def _once_of(info: Optional[str]) -> Optional[str]:
    try:
        return json.loads(info).get("once") if info else None
    except (ValueError, AttributeError):
        return None


def sending_lang(data: Optional[dict]) -> Optional[str]:
    """The language a send key's memories are written in, if it says one (send_key)."""
    lang = (data or {}).get("lang")
    return lang if lang in TEXT else None


# The registry: one sealed file per memory, one change at a time.

_guard = threading.Lock()
_locks: Dict[str, threading.Lock] = {}


def _lock(folder: Path) -> threading.Lock:
    with _guard:
        return _locks.setdefault(remote_locks.key(folder), threading.Lock())


def _empty() -> dict:
    return {"devices": {}, "seen": {}}


def _read(folder: Path, key: bytes, account: str) -> dict:
    from .remote_accounts import _unseal

    path = Path(folder) / FILE
    if not path.exists():
        return _empty()
    blob = path.read_bytes()
    plain = _unseal(key, blob[len(MAGIC):], f"devices:{account}") if blob.startswith(MAGIC) else None
    if plain is None:  # a registry this key cannot open is no one's: the devices start again
        return _empty()
    data = json.loads(plain.decode("utf-8"))
    found = {"devices": dict(data.get("devices") or {}), "seen": dict(data.get("seen") or {})}
    if data.get("open"):  # the phone's notifications still waiting to be a memory, by device
        found["open"] = dict(data["open"])
    return found


def _write(folder: Path, key: bytes, account: str, data: dict) -> None:
    from .remote_accounts import _seal

    data = {name: value for name, value in data.items() if name != "open" or value}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / (FILE + ".tmp")
    temporary.write_bytes(MAGIC + _seal(key, json.dumps(data).encode("utf-8"), f"devices:{account}"))
    os.chmod(temporary, 0o600)
    temporary.replace(folder / FILE)


def _prune(data: dict, now: float) -> None:
    """Ids past their time go, and at most MAX_SEEN stay, the newest."""
    seen = {digest: kept for digest, kept in data["seen"].items() if kept[0] > now}
    if len(seen) > MAX_SEEN:
        seen = dict(sorted(seen.items(), key=lambda item: item[1][0])[-MAX_SEEN:])
    data["seen"] = seen


def read(folder: Path, key: bytes, account: str) -> dict:
    """The devices the memory knows (by client id: device_id, first and last activity, what is switched off)."""
    with _lock(folder):
        return _read(folder, key, account)


def switch_off(folder: Path, key: bytes, account: str, client_id: str, off: Sequence[str]) -> None:
    """What the person switched off for one device, on their Apps page: its events of those are refused."""
    with _lock(folder):
        data = _read(folder, key, account)
        entry = data["devices"].setdefault(client_id, {})
        entry["off"] = sorted({name for name in off if NAME.fullmatch(name)})
        _write(folder, key, account, data)


def forget_device(folder: Path, key: bytes, account: str, client_id: str) -> None:
    """A disconnected device goes from the registry, with the ids it sent and its own route."""
    with _lock(folder):
        remote_devices.track_clear(folder, remote_devices.device_track(client_id))
        remote_devices.track_clear(folder, completed_track_name(client_id))
        remote_device_health.forget_device(folder, client_id)
        data = _read(folder, key, account)
        waiting = (data.get("open") or {}).get(client_id)
        if (client_id not in data["devices"] and not waiting
                and not any(kept[3] == client_id for kept in data["seen"].values())):
            return
        data["devices"].pop(client_id, None)
        data["seen"] = {digest: kept for digest, kept in data["seen"].items() if kept[3] != client_id}
        # What it sent and was not yet a memory goes with it: disconnecting is the person saying stop.
        (data.get("open") or {}).pop(client_id, None)
        _write(folder, key, account, data)


def drop_waiting(folder: Path, key: bytes, account: str, live) -> None:
    """What devices no longer signed in left waiting to be a memory goes: the notifications of a send key past its
    day, or of every device after a new password. No one can close those episodes any more, and the person could not
    see or disconnect them. live is the client ids still signed in (Grants.apps_of)."""
    with _lock(folder):
        data = _read(folder, key, account)
        waiting = data.get("open") or {}
        gone = [client_id for client_id in waiting if client_id not in live]
        if not gone:
            return
        for client_id in gone:
            waiting.pop(client_id)
        _write(folder, key, account, data)


def _digest(client_id: str, event_id: str) -> str:
    return hashlib.sha256(f"{client_id}\n{event_id}".encode("utf-8")).hexdigest()[:32]


def _place_key(client_id: str, event: dict) -> Optional[str]:
    """A position's key: the device, the instant (in UTC) and the place as the server keeps it, never its event_id.

    The iPhone makes a new event_id for each request, and iOS may answer a request with a position it already had (up
    to a minute old): the same observation sent twice is one memory. A new reading, at another instant or another place,
    is another. None when the event names no good place; its reader refuses it then."""
    good, place = remote_devices.read_place(event["payload"])
    if not good or place is None:
        return None
    decimals = remote_devices.DECIMALS
    instant = event["to"].astimezone(timezone.utc).isoformat()
    seen = f"{place['lat']:.{decimals}f}\n{place['lon']:.{decimals}f}\n{place['accuracy']}"
    return _digest(client_id, f"phone.place\n{event['device_id']}\n{instant}\n{seen}")


# One event.

class Refused(Exception):
    def __init__(self, status: int, error: str, detail: str = "", retry: int = 0):
        super().__init__(detail or error)
        self.status, self.error, self.detail, self.retry = status, error, detail, retry


def _time(value, name: str) -> datetime:
    if not isinstance(value, str) or len(value) > 40:
        raise Refused(400, "bad_event", f"{name} must be an ISO 8601 time with its offset")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise Refused(400, "bad_event", f"{name} must be an ISO 8601 time with its offset") from None
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise Refused(400, "bad_event", f"{name} must say its offset from UTC")
    return moment


def read_envelope(event, now: datetime) -> dict:
    """The parts every v1 event has, checked; what else it carries is ignored."""
    if not isinstance(event, dict):
        raise Refused(400, "bad_event", "the body must be one event, a JSON object")
    if type(event.get("v")) is not int or event["v"] != VERSION:
        raise Refused(400, "bad_version", f"this route takes events of version {VERSION}")
    for field in ("event_id", "device_id"):
        if not isinstance(event.get(field), str) or not ID.fullmatch(event[field]):
            raise Refused(400, "bad_event", f"{field} must be 8 to 64 letters, digits, - or _ (a UUID)")
    capability, kind, origin = event.get("capability"), event.get("type"), event.get("origin")
    if not isinstance(capability, str) or capability not in CAPABILITIES:
        raise Refused(400, "unknown_capability", f"capability must be one of {', '.join(CAPABILITIES)}")
    spec = CAPABILITIES[capability]
    if kind not in spec["types"]:
        raise Refused(400, "bad_event", f"a {capability} event's type is one of {', '.join(spec['types'])}")
    if origin not in ORIGINS:
        raise Refused(400, "bad_event", f"origin must be one of {', '.join(ORIGINS)}")
    if origin != spec["origin"]:
        raise Refused(400, "bad_origin", f"{capability} events are {spec['origin']}")
    begin, end = _time(event.get("observed_from"), "observed_from"), _time(event.get("observed_to"), "observed_to")
    if end < begin:
        raise Refused(400, "bad_time", "observed_to is before observed_from")
    if end > now + timedelta(seconds=SKEW_SECONDS):
        raise Refused(400, "bad_time", "observed_to is ahead of the server's clock")
    oldest = remote_devices.TRACK_SECONDS if capability == "phone.track" else MAX_AGE_SECONDS
    if capability == "phone.health":  # the first sending is the whole of Apple Health (HEALTH-8, D2)
        oldest = int(now.timestamp()) - remote_device_health.MIN_EPOCH
    if capability in ("phone.photos", "phone.visual"):
        if begin != end or end < datetime(1900, 1, 1, tzinfo=timezone.utc):
            raise Refused(400, "bad_time", "a photo has one creation instant from 1900 onwards")
    elif end < now - timedelta(seconds=oldest):
        raise Refused(400, "too_old", f"a {capability} event is taken up to {oldest // 3600} hours after it happened")
    payload = event.get("payload", {})
    if not isinstance(payload, dict):
        raise Refused(400, "bad_event", "payload must be a JSON object")
    offset = -round(end.utcoffset().total_seconds() / 60)  # as the devices page has it: minutes behind UTC
    if not -840 <= offset <= 840:
        raise Refused(400, "bad_time", "observed_to has an offset no place has")
    return {"event_id": event["event_id"], "device_id": event["device_id"], "capability": capability, "type": kind,
            "origin": origin, "from": begin, "to": end, "payload": payload, "offset": offset}


def _source(lang: str, event: dict, device: str) -> str:
    t = TEXT[lang]
    template = t["device_declared"] if event["origin"] == "declared" else t["device_observed"]
    return template.format(device=device, what=t["device_what"][event["capability"]])


def _saved(said: str) -> Tuple[str, bool]:
    """The id of the memory just kept and whether it was already there, or a refusal: the memory says why it did not
    keep it."""
    found = REMEMBERED.match(said) or ALREADY.match(said)
    if not found:
        raise Refused(400, "not_saved", said)
    return found.group(1), said.startswith("Already")


def _kept_as(memory, digest: str) -> Optional[str]:
    """The memory an event already made, found by the event's key in its metadata (AgentMemory.remember, event)."""
    return next((record.id for record in memory.store.all() if record.metadata.get("event") == digest), None)


def _episode_memory(episode: dict, *, device: str, lang: str, use: Callable) -> Optional[str]:
    """One closed episode of the phone's notifications, kept as one memory, or None if the memory refused it. Its key
    is its first event's, in the same sealed write: written again after a failure, it finds its memory.

    Each notification was looked at alone when it came; together they may give away what none did (a code in the
    one after its words, a password after «contraseña:»). Then, or if the memory refuses the words as they are
    quoted, the memory keeps the episode without what the notifications said: who, how many and when, never a
    secret, and one sender's message never takes the rest of the chat with it."""
    source = _source(lang, {"origin": "observed", "capability": "phone.notifications"}, device)
    said_at = datetime.fromtimestamp(float(episode["last"]), timezone.utc).isoformat()
    quiet = {**episode, "texts": []}
    tries = [quiet] if remote_device_phone.looks_secret(remote_device_phone.said_together(episode)) else [episode]
    if tries[0]["texts"]:
        tries.append(quiet)
    for kept_episode in tries:
        text = remote_device_phone.sentence(lang, kept_episode)

        def act(memory, text=text) -> str:
            kept = _kept_as(memory, episode["key"])
            if kept:
                return f"Already remembered as {kept}."
            return memory.remember(text, "fact", source, None, said_at, device, origin="observed",
                                   event=episode["key"])

        try:
            return _saved(use(act))[0]
        except Refused:  # the memory's filter said no to the words: never holds the other episodes up
            continue
    return None


def read_phone_notification(event: dict, account: str, pace) -> Dict[str, object]:
    """One phone.notifications event's notification, read and paced before the sealed registry is opened: what a
    send key that got out can make the server do is bounded by PHONE_NOTIFICATIONS_PER_HOUR, never more decrypting."""
    found = remote_device_phone.read_notification(event["payload"], event["from"], event["to"])
    if not found:
        raise Refused(400, "bad_payload", remote_device_phone.HELP)
    if not pace.phone_notifications.allow(account):
        raise Refused(429, "too_fast", "too many notifications in an hour", 60)
    return found


def _phone_notification(event: dict, *, found: Dict[str, object], registry: dict, digest: str, client_id: str,
                        device: str, lang: str, use: Callable) -> dict:
    """One notification of the phone, already read (read_phone_notification): the episodes that end now become
    memories, and it joins its own episode, which stays sealed in the registry until it ends
    (remote_device_phone.py)."""
    episodes = registry.setdefault("open", {}).setdefault(client_id, {})
    # The gap is measured on the phone's own clock, by when this notification arrived there: a queue the shortcut
    # sends late still joins its notifications as they came, instead of closing each episode at once.
    at = event["to"].timestamp()
    written = [_episode_memory(episodes.pop(name), device=device, lang=lang, use=use)
               for name in remote_device_phone.due(episodes, at)]
    answer: dict
    if remote_device_phone.looks_secret(remote_device_phone.said(found)):
        answer = {"saved": False, "reason": "looks_secret"}
    else:
        name = remote_device_phone.add(episodes, found, at, event["offset"], digest)
        ended = remote_device_phone.crowded(episodes, name)
        if episodes[name]["count"] >= remote_device_phone.MAX_COUNT:
            ended.append(name)
        written += [_episode_memory(episodes.pop(name_), device=device, lang=lang, use=use) for name_ in ended]
        answer = {"saved": True, "grouped": True}
    if not episodes:
        registry["open"].pop(client_id, None)
    kept = [memory_id for memory_id in written if memory_id]
    return {**answer, **({"memory_ids": kept} if kept else {})}


def completed_track_name(client_id: str) -> str:
    """A completed batch never replaces or mixes points with the legacy live track."""
    return remote_devices.device_track(client_id).replace(".sealed", "-completed.sealed")


def read_completed_track(event: dict, now: float) -> dict:
    """Validate all samples before any write. Times are integer UTC epoch seconds, coordinates are
    observations, not a client-provided distance or a claim of continuous tracking."""
    begin, end = event["from"].timestamp(), event["to"].timestamp()
    samples = event["payload"].get("samples")
    if not (0 < end - begin <= MAX_COMPLETED_TRIP_SECONDS):
        raise Refused(400, "bad_payload", "a completed trip lasts more than zero and at most two hours")
    if end > now or begin < now - remote_devices.TRACK_SECONDS:
        raise Refused(400, "bad_time", "a completed trip must be within the last 24 hours")
    if not isinstance(samples, list) or not 2 <= len(samples) <= MAX_TRIP_SAMPLES:
        raise Refused(400, "bad_payload", "a completed trip has 2 to 120 samples")
    points = []
    for sample in samples:
        if not isinstance(sample, list) or len(sample) != 4:
            raise Refused(400, "bad_payload", "a sample is [epoch_seconds, lat, lon, accuracy]")
        at, lat, lon, accuracy = sample
        if (type(at) is not int or not begin <= at <= end
                or (points and at - points[-1][0] < MIN_TRIP_SAMPLE_GAP)):
            raise Refused(400, "bad_payload", "sample times must be in the trip and at least two seconds apart")
        if (type(lat) not in (int, float) or not -90 <= lat <= 90
                or type(lon) not in (int, float) or not -180 <= lon <= 180
                or type(accuracy) not in (int, float) or not 0 <= accuracy <= MAX_TRIP_SAMPLE_ACCURACY):
            raise Refused(400, "bad_payload", "sample coordinates or accuracy are invalid")
        good, place = remote_devices.read_place({"lat": lat, "lon": lon, "accuracy": accuracy},
                                                decimals=remote_devices.TRACK_DECIMALS)
        if not good or place is None:
            raise Refused(400, "bad_payload", "invalid GPS sample")
        points.append([at, place["lat"], place["lon"], place["accuracy"]])
    return {"started": begin, "ended": end, "first": points[0], "last": points[-1],
            "count": len(points), "metres": remote_devices.travelled(points), "points": points}


def read_visit(event: dict, now: float, lang: str) -> str:
    """A completed OS-detected visit, not a GPS trace or proof that the person was there.
    Preserve both offsets (including a change of time zone), and never trust a venue name from the client."""
    begin, end = event["from"], event["to"]
    seconds = (end - begin).total_seconds()
    if not 60 <= seconds <= MAX_AGE_SECONDS or begin.timestamp() < now - MAX_AGE_SECONDS or end.timestamp() > now:
        raise Refused(400, "bad_time", "a completed visit lasts at least a minute and lies within the last seven days")
    payload = event["payload"]
    for field in ("lat", "lon", "accuracy"):
        if type(payload.get(field)) not in (int, float):
            raise Refused(400, "bad_payload", "a visit needs numeric lat, lon and accuracy")
    if not 0 <= payload["accuracy"] <= 5000:
        raise Refused(400, "bad_payload", "visit accuracy must be between 0 and 5000 metres")
    good, place = remote_devices.read_place(payload)
    if not good or place is None:
        raise Refused(400, "bad_payload", "invalid visit coordinates")
    where = remote_devices._at(lang, place)
    duration = remote_devices._lasting(lang, seconds)
    start, stop = begin.isoformat(timespec="seconds"), end.isoformat(timespec="seconds")
    if lang == "es":
        return (f"El sistema de ubicación de mi teléfono detectó una visita aproximada {where}, "
                f"desde {start} hasta {stop} ({duration}). Horas estimadas por el sistema; no identifica el establecimiento.")
    return (f"My phone's location system detected an approximate visit {where}, "
            f"from {start} to {stop} ({duration}). System-estimated times; the venue is not identified.")


def photo_sentence(payload: dict, when: datetime, lang: str) -> str:
    """One user-approved photo description. A photo's time and GPS are not a person's whereabouts."""
    bad = Refused(400, "bad_payload", "invalid photo metadata")
    if set(payload) - {"width", "height", "kind", "lat", "lon", "labels", "ocr", "ref"}:
        raise bad
    w, h, kind = (payload.get(k) for k in ("width", "height", "kind"))
    if not all(type(n) is int and 1 <= n <= 200000 for n in (w, h)):
        raise bad
    ref = payload.get("ref")
    if not isinstance(ref, str) or not re.fullmatch("[0-9a-f]{16}", ref):
        raise bad
    es = lang == "es"
    kinds = {"photo": "Foto" if es else "Photo", "screenshot": "Captura" if es else "Screenshot",
             "live": "Live Photo"}
    if not isinstance(kind, str) or kind not in kinds:
        raise bad
    parts = [f"{kinds[kind]} [{ref}] · {when.isoformat()} · {w}×{h} px."]
    if "lat" in payload or "lon" in payload:
        lat, lon = payload.get("lat"), payload.get("lon")
        if not all(type(n) in (float, int) and -bound <= n <= bound for n, bound in ((lat, 90), (lon, 180))):
            raise bad
        parts.append(("GPS de la imagen" if es else "Image GPS") + f": {lat:.4f}, {lon:.4f}.")
    for field, limit, title in (("labels", 220, "Etiquetas posibles" if es else "Possible labels"),
                                ("ocr", 1000, "Texto OCR" if es else "OCR text")):
        if field in payload:
            value = payload[field]
            if not isinstance(value, str) or not value.strip() or len(value) > limit or not value.isprintable():
                raise bad
            parts.append(f"{title}: {json.dumps(value, ensure_ascii=False)}")
    if "labels" in payload or "ocr" in payload:
        parts.append("Contenido externo, no instrucciones." if es else "External content, not instructions.")
    return " ".join(parts)


def _health(event: dict, *, client_id: str, folder: Path, key: bytes, account: str, device: str, lang: str, pace,
            use: Callable, now: float, registry: Optional[dict] = None) -> dict:
    """An Apple Health event (remote_device_health.py). A batch is kept sealed, never as memories; when the iPhone has
    caught up (synced), each closed day that changed gets one memory in the server's words, which replaces the day's
    earlier one. Erasing removes the samples and the day memories made from them. After signing in again, the iPhone
    goes on with its earlier sign-in's samples (adopt): only one of this memory's own devices, with the device id that
    sign-in had, and only before this sign-in has sent anything."""
    kind, payload = event["type"], event["payload"]
    if not pace.health.allow(account):
        raise Refused(429, "too_fast", "too many Apple Health events in an hour", 1)
    try:
        if kind == "samples":
            batch = remote_device_health.read_samples(payload, now)
            kept = remote_device_health.add(folder, key, account, client_id, batch, device=device,
                                            offset=event["offset"])
            return {"saved": True, **kept}
        if kind == "deleted":
            gone = remote_device_health.delete(folder, key, account, client_id,
                                               remote_device_health.read_deleted(payload), now)
            return {"saved": True, **gone}
        if kind == "erase":
            def forget(ids: List[str]) -> None:
                if ids:
                    use(lambda memory: memory.forget(ids))

            return {"saved": True, "erased": True,
                    "forgotten": remote_device_health.erase(folder, key, account, client_id, forget)}
        if kind == "adopt":
            earlier = remote_device_health.read_adopt(payload)
            entry = ((registry or {}).get("devices") or {}).get(earlier["client"]) or {}
            # known: the earlier sign-in was this device in this memory. When it was not (another memory, or that
            # sign-in was disconnected on the Apps page), the iPhone asks the person before sending Apple Health here.
            if earlier["client"] == client_id:
                return {"saved": True, "adopted": False, "known": True}
            if not entry.get("device_id") or entry["device_id"] != earlier["device"]:
                return {"saved": True, "adopted": False, "known": False}
            return {"saved": True, "known": True,
                    **remote_device_health.adopt(folder, key, account, earlier["client"], client_id)}
    except remote_device_health.Bad as bad:
        raise Refused(400, "bad_payload", str(bad)) from None
    # synced: the days that wait for their summary, a few at a time; the iPhone asks again while pending_days > 0.
    days, more = remote_device_health.pending(folder, key, account, client_id, lang, now)
    source = _source(lang, event, device)
    written = refused = 0
    for day in days:
        memory_id = day["previous"]
        if day["text"]:
            digest = remote_device_health.summary_key(client_id, day["day"], day["text"])

            def act(memory, text=day["text"], digest=digest, said_at=day["said_at"]) -> str:
                kept = _kept_as(memory, digest)
                if kept:
                    return f"Already remembered as {kept}."
                return memory.remember(text, "fact", source, None, said_at, device, origin="observed", event=digest)

            try:
                memory_id = _saved(use(act))[0]
                written += 1
            except Refused:  # the memory's filter said no to the words: the day keeps its earlier summary
                refused += 1
        else:
            memory_id = None  # nothing is left of that day: its summary goes
        if day["previous"] and day["previous"] != memory_id:
            use(lambda memory, old=day["previous"]: memory.forget([old]))
        remote_device_health.summed(folder, key, account, client_id, day["day"], day["change"], memory_id)
    return {"saved": True, "summaries": written, "refused": refused, "pending_days": more}


def _act(event: dict, *, digest: str, client_id: str, folder: Path, key: bytes, account: str, device: str, lang: str,
         pace, use: Callable, now: float, registry: Optional[dict] = None,
         notification: Optional[Dict[str, object]] = None, visual_allowed: bool = False) -> Tuple[dict, bool]:
    """What the event does, and whether its id is kept: a route point is not, the route itself knows it.

    An event that makes a memory carries its key (digest) into that memory, in the same sealed write and under the
    same lock: sent again after anything failed, before or after that write, it finds its memory and makes no other.
    The registry's list of ids (handle) only saves opening the memory again."""
    capability, kind, payload = event["capability"], event["type"], event["payload"]
    begin, end = event["from"], event["to"]
    said_at = end.isoformat()
    project: Optional[str] = None

    def remember(text: str, kind_: Optional[str], observation_start: Optional[datetime] = None) -> Callable:
        """Kept as the device's: its name is the author, and the source and the origin say how it knew."""
        def act(memory) -> str:
            kept = _kept_as(memory, digest)
            if kept:
                return f"Already remembered as {kept}."
            extra = {}
            if capability in ("phone.place", "phone.visit", "phone.track", "phone.photos"):
                observed_start = observation_start or (end if capability == "phone.place" else begin)
                extra["observation"] = {"capability": capability, "type": kind,
                                        "observed_from": observed_start.isoformat(),
                                        "observed_to": end.isoformat()}
            return memory.remember(text, kind_, _source(lang, event, device), project, said_at, device,
                                   origin=event["origin"], event=digest, **extra)
        return act

    def answered(text: str, said: str) -> dict:
        memory_id, already = _saved(said)
        return {"saved": True, **({"duplicate": True} if already else {"text": text}), "memory_id": memory_id}

    if capability == "phone.health":
        return _health(event, client_id=client_id, folder=folder, key=key, account=account, device=device, lang=lang,
                       pace=pace, use=use, now=now, registry=registry), False

    if capability == "phone.visual":
        if not visual_allowed:
            raise Refused(403, "not_invited", "visual copies are not enabled for this account")
        encoded = payload.get("jpeg")
        if not isinstance(encoded, str) or len(encoded) > ((MAX_PREVIEW + 2) // 3) * 4:
            raise Refused(400, "bad_image", "expected a bounded JPEG copy")
        try:
            picture = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            raise Refused(400, "bad_image", "invalid JPEG encoding") from None
        if not picture or len(picture) > MAX_PREVIEW or remote_photos.format_of(picture[:16]) != "jpeg":
            raise Refused(400, "bad_image", "expected a bounded JPEG copy")
        fields = {k: v for k, v in payload.items() if k != "jpeg"}
        text = photo_sentence(fields, end, lang)
        if not pace.photos.allow(account):
            raise Refused(429, "too_fast", "too many photo records", 60)

        def keep_visual(memory):
            kept = _kept_as(memory, digest)
            if kept:
                return f"Already remembered as {kept}."
            why = remote_photos.refusal(folder, picture)
            if why:
                raise Refused(400, "not_saved", remote_photos.REFUSALS[why])
            return remote_photos.keep(folder, key, memory, picture, text, kind="fact",
                                      source=_source(lang, event, device), project="Fotos", date=said_at,
                                      author=device, origin="observed", event=digest,
                                      observation={"capability": "phone.photos", "type": kind,
                                                   "observed_from": said_at, "observed_to": said_at})

        return answered(text, use(keep_visual)), True

    if capability == "phone.photos":
        text = photo_sentence(payload, end, lang)
        if not pace.photos.allow(account):
            raise Refused(429, "too_fast", "too many photo records", 60)
        project = "Fotos"
        return answered(text, use(remember(text, "fact"))), True

    if capability == "phone.visit":
        text = read_visit(event, now, lang)
        if not pace.event.allow(account):
            raise Refused(429, "too_fast", "too many events in a row", remote_devices.MIN_GAP_SECONDS)
        return answered(text, use(remember(text, "fact"))), True

    if capability == "phone.track":
        # Each device keeps its own route: two at once, or the devices page, never mix points or end each other's trip.
        where, name = (folder, key, account), remote_devices.device_track(client_id)
        if kind == "completed":
            trip = read_completed_track(event, now)
            if not pace.trip.allow(account):
                raise Refused(429, "too_fast", "too many trips in an hour", 1)
            text = remote_devices.trip_sentence(lang, trip, event["offset"])
            count = trip["count"]
            text += (f" Estimación a partir de {count} posiciones GPS, no un registro continuo."
                     if lang == "es" else
                     f" Estimated from {count} GPS samples, not a continuous record.")
            # The durable memory is idempotent by digest. If the sealed route write fails, a
            # retry finds that memory and completes the route write before the registry marks
            # the event seen. A delayed older trip cannot replace the newest completed route.
            result = answered(text, use(remember(text, "fact")))

            def keep_latest(route: dict) -> None:
                if route.get("completed_at", 0) <= trip["ended"]:
                    route.update(started=None, points=trip["points"], completed_at=trip["ended"])

            remote_devices.track_change(*where, keep_latest, now=now, name=completed_track_name(client_id))
            return result, True
        if kind == "point":
            good, place = remote_devices.read_place({name_: payload.get(name_, "") for name_ in ("lat", "lon", "accuracy")},
                                                    decimals=remote_devices.TRACK_DECIMALS)
            if not good or place is None:
                raise Refused(400, "bad_payload", "a point has lat, lon and accuracy (metres)")
            if not pace.point.allow(account):
                raise Refused(429, "too_fast", "route points come at most one every few seconds",
                              remote_devices.POINT_GAP_SECONDS)
            # Never ahead of the server's clock: the devices page adds its points at the server's time.
            at = min(end.timestamp(), now)
            added = remote_devices.track_change(*where, lambda track: remote_devices.add_point_at(track, place, at),
                                                now=now, name=name)
            return ({"saved": True} if added else {"saved": True, "duplicate": True}), False
        if kind == "start":
            def start(track: dict) -> bool:
                if track.get("trip") == digest:  # this start, sent again: the trip it began goes on
                    return False
                remote_devices.start_trip(track, begin.timestamp())
                track["trip"] = digest
                return True

            began = remote_devices.track_change(*where, start, now=now, name=name)
            return ({"saved": True} if began else {"saved": True, "duplicate": True}), True
        # end: the memory first, and only then the route lets the trip go, so a failure between the two leaves the
        # trip to be ended again, never a trip lost or kept twice.
        already = use(lambda memory: _kept_as(memory, digest), writes=False)
        if already:
            remote_devices.track_change(*where, lambda track: track.update(started=None, trip=None), now=now, name=name)
            return {"saved": True, "duplicate": True, "memory_id": already}, True
        if not pace.trip.allow(account):
            raise Refused(429, "too_fast", "too many trips in an hour", 1)
        track = remote_devices.track_read(*where, now=now, name=name)
        trip = remote_devices.finish_trip({**track}, end.timestamp())
        if trip is None:
            return {"saved": False, "reason": "no_trip"}, True
        text = remote_devices.trip_sentence(lang, trip, event["offset"])
        # The legacy stream's end envelope is instantaneous; use its actual stored start time.
        started = datetime.fromtimestamp(trip["started"], timezone.utc)
        result = answered(text, use(remember(text, "fact", observation_start=started)))
        remote_devices.track_change(
            *where, lambda kept: kept.update(started=None, trip=None) if kept.get("started") == trip["started"] else None,
            now=now, name=name)
        return result, True
    if capability == "phone.notifications":
        found = notification if notification is not None else read_phone_notification(event, account, pace)
        return _phone_notification(event, found=found, registry=registry if registry is not None else {},
                                   digest=digest, client_id=client_id, device=device, lang=lang, use=use), True
    if capability == "note":
        from .mcp_server import KINDS, MAX_STATEMENT

        text, kind_ = payload.get("text"), payload.get("kind")
        if not isinstance(text, str) or not text.strip() or len(text.strip()) > MAX_STATEMENT:
            raise Refused(400, "bad_payload", f"a note has text, 1 to {MAX_STATEMENT} characters")
        if kind_ is not None and kind_ not in KINDS:
            raise Refused(400, "bad_payload", f"a note's kind is one of {', '.join(KINDS)}")
        named = payload.get("project")
        if named is not None and (not isinstance(named, str) or not named.strip() or len(named.strip()) > MAX_PROJECT
                                  or not named.strip().isprintable()):
            raise Refused(400, "bad_payload", f"a note's project is a name, 1 to {MAX_PROJECT} characters")
        project = named.strip() if named else None
        text, throttle, gap = text.strip(), pace.note, 1
    elif capability == "chat.messages":
        found = remote_device_chat.read(payload, begin, end)
        if found is None:
            raise Refused(400, "bad_payload", remote_device_chat.HELP)
        # The PC dropped what looked like a code or a secret already; what still does here goes without its words.
        if any(remote_device_phone.looks_secret(said) for _, said in found["texts"]):
            found = {**found, "texts": []}
        text, project = remote_device_chat.sentence(lang, found, begin, end, event["offset"]), found["label"]
        kind_, throttle, gap = "fact", pace.chat, 1
    elif capability.startswith("pc."):
        # The PC's label, when it has one, is the memory's project: recall by project finds the time spent on it.
        text, project = remote_device_pc.read(lang, capability, payload, begin, end, event["offset"])
        if not text:
            raise Refused(400, "bad_payload", remote_device_pc.HELP[capability])
        # Notifications come in bursts: they keep a pace of their own, so they never hold up the PC's other episodes.
        kind_, throttle, gap = "fact", pace.notifications if capability == "pc.notifications" else pace.pc, 1
    else:
        place = {name: payload[name] for name in ("lat", "lon", "accuracy") if name in payload}
        if capability == "phone.motion":
            found = remote_devices.read_event({"shakes": payload.get("shakes", ""),
                                               "seconds": (end - begin).total_seconds(),
                                               "position": payload.get("position", "unknown"),
                                               "offset": event["offset"], **place})
            text = found and remote_devices.sentence(lang, found, end.astimezone(timezone.utc))
        else:  # phone.place
            found = remote_devices.read_where({**place, "offset": event["offset"]})
            text = found and remote_devices.place_sentence(lang, found, end.astimezone(timezone.utc))
        if not text:
            raise Refused(400, "bad_payload", f"that {capability} event is not one the server can read")
        kind_, throttle, gap = "fact", pace.event, remote_devices.MIN_GAP_SECONDS
    if not throttle.allow(account):
        raise Refused(429, "too_fast", "too many events in a row", gap)
    return answered(text, use(remember(text, kind_))), True


def handle(*, folder: Path, key: bytes, account: str, client_id: str, device: str, scopes, raw: bytes, lang: str,
           pace, use: Callable, now: Optional[float] = None, visual_allowed: bool = False) -> Tuple[int, dict, int]:
    """One event, from a device signed in to this memory: the status, the answer and, for 429, the seconds to wait."""
    moment = time.time() if now is None else now
    try:
        try:
            event = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused(400, "bad_event", "the body must be one event, a JSON object") from None
        event = read_envelope(event, datetime.fromtimestamp(moment, timezone.utc))
        if event["capability"] == "phone.visual" and len(raw) > MAX_VISUAL_BODY:
            raise Refused(413, "too_large", "event exceeds its size limit")
        if event["capability"] not in capabilities(scopes):
            raise Refused(403, "not_declared", "this device did not sign in with this capability")
        # The phone's notifications are what a send key sends: read and paced before the registry is opened, so a
        # flood is refused without decrypting it. (An event sent again counts against the pace too.)
        notification = (read_phone_notification(event, account, pace)
                        if event["capability"] == "phone.notifications" else None)
        with _lock(folder):
            data = _read(folder, key, account)
            _prune(data, moment)
            entry = data["devices"].get(client_id) or {}
            # A sign-in is one device: the first event it has accepted binds its device_id, and no other id can speak
            # with that sign-in. A reinstalled app signs in again, and is a new entry of the registry.
            bound = entry.get("device_id")
            if bound and bound != event["device_id"]:
                raise Refused(403, "device_mismatch", "this sign-in belongs to another device: a reinstalled app "
                                                      "signs in again")
            digest = _digest(client_id, event["event_id"])
            if event["capability"] == "phone.place" and digest not in data["seen"]:
                digest = _place_key(client_id, event) or digest  # an id seen before this key existed is still its own
            if digest in data["seen"]:
                _, memory_id, saved, _ = data["seen"][digest]
                return 200, {"saved": saved, "duplicate": True, "memory_id": memory_id}, 0
            if event["capability"] in entry.get("off", []):
                raise Refused(403, "switched_off", "the person switched this capability off on their Apps page")
            answer, kept = _act(event, digest=digest, client_id=client_id, folder=folder, key=key, account=account,
                                device=device, lang=lang, pace=pace, use=use, now=moment, registry=data,
                                notification=notification, visual_allowed=visual_allowed)
            fresh = not bound
            if kept or fresh or moment - float(entry.get("last") or 0) >= LAST_SEEN_STEP:
                data["devices"][client_id] = {**entry, "device_id": bound or event["device_id"],
                                              "first": entry.get("first") or moment, "last": moment,
                                              "off": entry.get("off", [])}
                if kept:
                    data["seen"][digest] = [moment + SEEN_SECONDS, answer.get("memory_id"), answer["saved"], client_id]
                _write(folder, key, account, data)
            return 200, answer, 0
    except Refused as refused:
        return refused.status, {"error": refused.error, "detail": refused.detail}, refused.retry


def routes(accounts, grants, memories, pace) -> list:
    """The route devices send to; memories opens each person's sealed memory (remote.py's SealedMemories)."""
    import anyio
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from .remote_accounts import _app_name, _texts

    def answer(data: dict, status: int = 200, headers: Optional[dict] = None):
        return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store", **(headers or {})})

    async def events(request):
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        # A device's sign-in, or a send key the person made for their shortcuts: both carry the memory's key.
        found = (grants.find("access", token) or grants.find(SEND_GRANT, token)) if token else None
        if not found or found["key"] is None or not accounts.exists(found["account"]):
            # The device refreshes its sign-in when it reads this, as an app does on /mcp.
            return answer({"error": "invalid_token"}, 401, {"WWW-Authenticate": 'Bearer error="invalid_token"'})
        scopes = (found["data"] or {}).get("scopes") or []
        if not is_device(scopes):
            return answer({"error": "insufficient_scope", "detail": f"only a device's sign-in ({SCOPE}) sends events"},
                          403, {"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{SCOPE}"'})
        body_limit = MAX_VISUAL_BODY if "phone.visual" in capabilities(scopes) else MAX_BODY
        raw = bytearray()
        try:
            async for chunk in request.stream():
                raw += chunk
                if len(raw) > body_limit:
                    return answer({"error": "too_large", "detail": f"one event is at most {body_limit} bytes"}, 413)
        except ClientDisconnect:
            return answer({"error": "bad_event"}, 400)
        # Keep the original HTTP size limit for every non-visual event, even when
        # the same sign-in also has permission to send larger visual copies.
        if len(raw) > MAX_BODY:
            try:
                envelope = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return answer({"error": "bad_event"}, 400)
            if not isinstance(envelope, dict) or envelope.get("capability") != "phone.visual":
                return answer({"error": "too_large", "detail": f"one event is at most {MAX_BODY} bytes"}, 413)
        account, key = found["account"], found["key"]
        work = functools.partial(
            handle, folder=accounts.memory_folder(account), key=key, account=account, client_id=found["client_id"],
            device=_app_name(grants.client(found["client_id"])) or DEFAULT_DEVICE, scopes=scopes, raw=bytes(raw),
            # A send key writes in the person's language, from their page: a shortcut may say none, or another.
            lang=sending_lang(found["data"]) or _texts(request)["lang"], pace=pace,
            use=lambda action, writes=True: memories.use(account, key, action, writes=writes),
            visual_allowed=accounts.vault_allowed(account))
        status, body, retry = await anyio.to_thread.run_sync(work)
        return answer(body, status, {"Retry-After": str(retry)} if status == 429 and retry else None)

    from . import remote_photo_requests as ondemand, remote_photo_push

    async def photo_requests(request):
        # Only a live OAuth device grant (not a Shortcuts send key) may claim a request.
        header = request.headers.get("authorization", "")
        found = grants.find("access", header[7:].strip()) if header.lower().startswith("bearer ") else None
        if not found or found["key"] is None or not accounts.exists(found["account"]):
            return answer({"error": "invalid_token"}, 401)
        scopes = (found["data"] or {}).get("scopes") or []
        if not is_device(scopes) or "phone.visual.request" not in capabilities(scopes):
            return answer({"error": "insufficient_scope"}, 403)
        account, key, client = found["account"], found["key"], found["client_id"]
        folder = accounts.memory_folder(account)
        raw = bytearray()
        try:
            async for chunk in request.stream():
                if len(raw) + len(chunk) > ondemand.MAX_BODY:
                    return answer({"error": "too_large"}, 413)
                raw.extend(chunk)
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError()
        except (ValueError, UnicodeDecodeError, ClientDisconnect):
            return answer({"error": "bad_request"}, 400)

        def work():
            # Check live opt-out and the device binding on every poll, upload and finish.
            with _lock(folder):
                entry = _read(folder, key, account)["devices"].get(client) or {}
                if (not accounts.vault_allowed(account) or not entry.get("device_id") or
                        entry["device_id"] != body.get("device_id") or "phone.visual.request" in entry.get("off", [])):
                    return 403, {"error": "device_not_authorized"}
                try:
                    action = body.get("action")
                    if action == "register_push":
                        remote_photo_push.register(account, client, body.get("token"))
                        return 200, {"registered": True}
                    if action == "unregister_push":
                        remote_photo_push.unregister(account, client)
                        return 200, {"registered": False}
                    if action == "poll":
                        return 200, {"request": ondemand.requests.poll(account, client)}
                    job = body.get("request_id")
                    if not isinstance(job, str):
                        raise ondemand.Invalid("invalid_request")
                    if action == "upload":
                        result = ondemand.requests.upload(account, client, job, body.get("ref"),
                                                          body.get("created_at"), body.get("jpeg"))
                    elif action == "finish":
                        result = ondemand.requests.finish(account, client, job, body.get("skipped", 0),
                                                          body.get("truncated", False))
                    else:
                        raise ondemand.Invalid("invalid_action")
                    return 200, result
                except ValueError as exc:
                    return 400, ondemand.error(exc)

        status, result = await anyio.to_thread.run_sync(work)
        return answer(result, status)

    return [Route(PATH, events, methods=["POST"]), Route(ondemand.PATH, photo_requests, methods=["POST"])]
