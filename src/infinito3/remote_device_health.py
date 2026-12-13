"""Apple Health from the iPhone (phone.health, HEALTH-8): every sample, sealed per device and day, and one memory a day.

The iPhone reads Apple Health with HealthKit and sends, type by type, each sample it finds in batches (samples), the
UUIDs Apple Health no longer has (deleted), a word when it has caught up (synced) and the person's order to remove
all it sent (erase). After signing in again (a new sign-in is a new folder), it first asks to go on with its earlier
sign-in's folder (adopt), so the history is neither sent again nor kept twice. docs/INFINITO_HEALTH8_FULL_SYNC_2026-12-12.md.

The samples are not memories: a day of a watch is thousands of them. They are kept sealed with the memory's key, one
file per device and UTC day (health-<hash>/<YYYY-MM-DD>.sealed), each sample once by its HealthKit UUID, with no time
limit, and in the backups (remote_backup.py). A state file beside them (state.sealed) keeps what each type holds, the
local days changed since their summary and the memory that sums each day up. When the iPhone has caught up, the server
writes one memory per closed local day: the day's values by source, in its own words, never a model's. A day that
changes after its summary gets a new one, which replaces it.

A batch's event_id is not kept in the registry of ids (remote_device_api.py), as a route point's is not: there are
thousands, and the HealthKit UUIDs already make a batch sent again harmless.
"""
import base64
import hashlib
import json
import math
import os
import re
import shutil
import threading
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import remote_locks

CAPABILITY = "phone.health"
TYPES = ("samples", "deleted", "synced", "erase", "adopt")
# Apple Health keeps nothing this old that a person measured; a sample from before it is a device's mistake.
MIN_EPOCH = 946_684_800  # 2000-01-01T00:00:00Z
SKEW_SECONDS = 300
# A batch fits in one event of the Device API (MAX_BODY, 16 KB): about 200 samples of a quantity.
MAX_SAMPLES = 400
# A sample lasts at most this long: a night in bed, a long hike, a day's total written by an app.
MAX_SPAN_SECONDS = 7 * 86400
MAX_SOURCES = 16
MAX_SOURCE_TEXT = 80
MAX_DELETED = 1000
MAX_EXTRAS = 6
MAX_VALUE = 1e12
# A synced event writes at most this many day summaries; the iPhone sends it again while more wait.
SUMMARIES_PER_SYNC = 31
# A deleted UUID the iPhone cannot date is looked for in this many recent UTC days.
RECENT_DAYS = 31
KINDS = ("cumulative", "discrete", "category", "workout")
TYPE = re.compile(r"HK(Quantity|Category|Workout|Correlation)TypeIdentifier[A-Za-z0-9]{0,80}")
UNIT = re.compile(r"[A-Za-z0-9%/*^().°_ -]{1,24}")
EXTRA = re.compile(r"[a-z][a-z0-9_]{0,15}")
SAMPLE_ID = re.compile(r"[A-Za-z0-9-]{8,64}")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
FOLDER = re.compile(r"health-[0-9a-f]{16}")
# An OAuth client id and a device id, as the earlier sign-in had them (adopt).
CLIENT = re.compile(r"[A-Za-z0-9._~:-]{1,200}")
DEVICE = re.compile(r"[A-Za-z0-9_-]{8,64}")
MAGIC = b"HLT1"
STATE = "state.sealed"
SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
# One memory is at most MAX_STATEMENT (2000) characters (mcp_server.py): the summary leaves room for its last words.
MAX_SUMMARY = 1900
PAGE_SIZE, MAX_PAGE_SIZE = 50, 200
PAGE_CHARS, MIN_PAGE_CHARS, MAX_PAGE_CHARS = 16_000, 2_000, 32_000

# HKCategoryValueSleepAnalysis.
SLEEP_STAGES = {0: "in_bed", 1: "asleep", 2: "awake", 3: "core", 4: "deep", 5: "rem"}
ASLEEP = ("asleep", "core", "deep", "rem")
# A few HKWorkoutActivityType values by name; the others are said by number.
WORKOUTS = {
    "es": {37: "carrera", 52: "caminata", 13: "ciclismo", 46: "natación", 24: "senderismo", 20: "fuerza",
           50: "fuerza tradicional", 63: "HIIT", 57: "yoga", 16: "elíptica", 35: "remo", 3000: "otro"},
    "en": {37: "running", 52: "walking", 13: "cycling", 46: "swimming", 24: "hiking", 20: "strength",
           50: "traditional strength", 63: "HIIT", 57: "yoga", 16: "elliptical", 35: "rowing", 3000: "other"},
}
# The types a person looks at most, first and by name; any other by its HealthKit name.
LABELS = {
    "HKQuantityTypeIdentifierStepCount": ("Pasos", "Steps"),
    "HKQuantityTypeIdentifierDistanceWalkingRunning": ("Distancia andando o corriendo", "Walking and running distance"),
    "HKQuantityTypeIdentifierActiveEnergyBurned": ("Energía activa", "Active energy"),
    "HKQuantityTypeIdentifierBasalEnergyBurned": ("Energía en reposo", "Resting energy"),
    "HKQuantityTypeIdentifierFlightsClimbed": ("Pisos subidos", "Flights climbed"),
    "HKQuantityTypeIdentifierAppleExerciseTime": ("Minutos de ejercicio", "Exercise minutes"),
    "HKQuantityTypeIdentifierAppleStandTime": ("Tiempo de pie", "Stand time"),
    "HKQuantityTypeIdentifierHeartRate": ("Frecuencia cardíaca", "Heart rate"),
    "HKQuantityTypeIdentifierRestingHeartRate": ("Frecuencia cardíaca en reposo", "Resting heart rate"),
    "HKQuantityTypeIdentifierWalkingHeartRateAverage": ("Pulso medio caminando", "Walking heart rate average"),
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": ("Variabilidad cardíaca", "Heart rate variability"),
    "HKQuantityTypeIdentifierOxygenSaturation": ("Oxígeno en sangre", "Blood oxygen"),
    "HKQuantityTypeIdentifierRespiratoryRate": ("Frecuencia respiratoria", "Respiratory rate"),
    "HKQuantityTypeIdentifierBodyMass": ("Peso", "Weight"),
    "HKQuantityTypeIdentifierBodyFatPercentage": ("Grasa corporal", "Body fat"),
    "HKQuantityTypeIdentifierBodyTemperature": ("Temperatura corporal", "Body temperature"),
    "HKQuantityTypeIdentifierBloodPressureSystolic": ("Tensión sistólica", "Systolic blood pressure"),
    "HKQuantityTypeIdentifierBloodPressureDiastolic": ("Tensión diastólica", "Diastolic blood pressure"),
    "HKQuantityTypeIdentifierVO2Max": ("VO2 máx.", "VO2 max"),
    SLEEP: ("Sueño", "Sleep"),
    "HKCategoryTypeIdentifierMindfulSession": ("Minutos de atención plena", "Mindful minutes"),
    "HKWorkoutTypeIdentifier": ("Entrenamientos", "Workouts"),
}
UNITS = {"count": "", "count/min": "lpm", "degC": "°C", "%": "%"}
COVERAGE = ("Only the Apple Health samples this person's iPhone sent, by source, as each source wrote them. Sources "
            "overlap (a watch and the phone both count steps): never add their values together. A missing type, day or "
            "sample is not a zero: the iPhone may not have sent it yet, or the person did not allow it.")


class Bad(ValueError):
    """What is wrong with a phone.health event's payload, said back to the device as bad_payload."""


# Reading an event.

def _text(value, most: int) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and len(value) <= most and value.isprintable() else None


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and abs(value) <= MAX_VALUE


def _epoch(value, now: float) -> bool:
    return type(value) is int and MIN_EPOCH <= value <= now + SKEW_SECONDS


def _type(payload: dict) -> str:
    named = payload.get("type")
    if not isinstance(named, str) or not TYPE.fullmatch(named):
        raise Bad("type is a HealthKit type identifier, such as HKQuantityTypeIdentifierStepCount")
    return named


def read_zone(payload: dict) -> Optional[str]:
    """The iPhone's time zone (IANA), so each sample falls on the person's own day even across a change of hour."""
    zone = payload.get("tz")
    if zone is None:
        return None
    if not isinstance(zone, str) or len(zone) > 64:
        raise Bad("tz is an IANA time zone name, such as Europe/Madrid")
    try:
        ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError):
        raise Bad("tz is an IANA time zone name, such as Europe/Madrid") from None
    return zone


def read_samples(payload: dict, now: float) -> dict:
    """A batch of one type's samples, checked whole before anything is written. A sample is [uuid, start, end, value,
    source] (and, for a workout, a few numbers by name); times are whole seconds since 1970 in UTC, source is the index
    of [name, bundle] in sources. Nothing in it is free text but the sources' names, which are only quoted."""
    named = _type(payload)
    kind = payload.get("kind")
    if kind not in KINDS:
        raise Bad(f"kind is one of {', '.join(KINDS)}")
    unit = None
    if kind in ("cumulative", "discrete"):
        unit = payload.get("unit")
        if not isinstance(unit, str) or not UNIT.fullmatch(unit):
            raise Bad("a quantity's unit is a HealthKit unit, such as count or count/min")
    sources = payload.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_SOURCES:
        raise Bad(f"sources is a list of 1 to {MAX_SOURCES} [name, bundle]")
    known = []
    for source in sources:
        pair = [_text(part, MAX_SOURCE_TEXT) for part in source] if isinstance(source, list) and len(source) == 2 else []
        if len(pair) != 2 or None in pair:
            raise Bad(f"a source is [name, bundle], each 1 to {MAX_SOURCE_TEXT} printable characters")
        known.append(pair)
    samples = payload.get("samples")
    if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise Bad(f"samples is a list of 1 to {MAX_SAMPLES} samples")
    rows, seen, index = [], set(), 0

    def bad(text: str) -> Bad:  # which sample, so the iPhone sets only that one aside and sends the rest again
        return Bad(f"sample {index}: {text}")

    for index, sample in enumerate(samples):
        if not isinstance(sample, list) or len(sample) not in (5, 6):
            raise bad("a sample is [uuid, start, end, value, source] and, for a workout, its numbers")
        uid, start, end, value, source = sample[:5]
        uid = uid.lower() if isinstance(uid, str) else uid
        if not isinstance(uid, str) or not SAMPLE_ID.fullmatch(uid) or uid in seen:
            raise bad("each sample has its own HealthKit UUID")
        if not (_epoch(start, now) and _epoch(end, now)) or end < start or end - start > MAX_SPAN_SECONDS:
            raise bad("a sample's start and end are whole UTC seconds after 2000, not ahead of the server, at most "
                      "seven days apart")
        if not _number(value) or (kind in ("category", "workout") and type(value) is not int):
            raise bad("a sample's value is a number (a whole number for a category or a workout)")
        if type(source) is not int or not 0 <= source < len(known):
            raise bad("a sample's source is the index of one of sources")
        row = [uid, start, end, value, source]
        if len(sample) == 6:
            extras = sample[5]
            if (not isinstance(extras, dict) or len(extras) > MAX_EXTRAS
                    or not all(isinstance(name, str) and EXTRA.fullmatch(name) and _number(number)
                               for name, number in extras.items())):
                raise bad(f"a sample's extras are at most {MAX_EXTRAS} numbers by short lowercase name")
            if extras:
                row.append(dict(extras))
        seen.add(uid)
        rows.append(row)
    return {"type": named, "kind": kind, "unit": unit, "sources": known, "samples": rows, "tz": read_zone(payload)}


def read_deleted(payload: dict) -> dict:
    """The UUIDs of one type that Apple Health no longer has, each with the local day of its sample if the iPhone
    knows it ([uuid, "YYYY-MM-DD"] or [uuid, null])."""
    named = _type(payload)
    items = payload.get("deleted")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_DELETED:
        raise Bad(f"deleted is a list of 1 to {MAX_DELETED} [uuid, day or null]")
    gone = []
    for item in items:
        if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
            raise Bad("a deleted sample is [uuid, day or null]")
        uid, day = item[0].lower(), item[1]
        if not SAMPLE_ID.fullmatch(uid):
            raise Bad("a deleted sample's uuid is a HealthKit UUID")
        if day is not None:
            if not isinstance(day, str) or not DAY.fullmatch(day):
                raise Bad("a deleted sample's day is YYYY-MM-DD or null")
            try:
                date.fromisoformat(day)
            except ValueError:
                raise Bad("a deleted sample's day is YYYY-MM-DD or null") from None
        gone.append([uid, day])
    return {"type": named, "deleted": gone}


def read_adopt(payload: dict) -> dict:
    """The sign-in the iPhone used before this one: its OAuth client id and its device id."""
    client, device = payload.get("client"), payload.get("device")
    if not isinstance(client, str) or not CLIENT.fullmatch(client):
        raise Bad("client is the earlier sign-in's OAuth client id")
    if not isinstance(device, str) or not DEVICE.fullmatch(device):
        raise Bad("device is the earlier sign-in's device id")
    return {"client": client, "device": device}


# The sealed files of one device.

_guard = threading.Lock()
_locks: Dict[str, threading.Lock] = {}


def folder_name(client_id: str) -> str:
    """One device's folder, beside the memory, by a hash of its sign-in: two iPhones never mix their samples."""
    return f"health-{hashlib.sha256(client_id.encode('utf-8')).hexdigest()[:16]}"


def _lock(base: Path) -> threading.Lock:
    with _guard:
        return _locks.setdefault(remote_locks.key(base), threading.Lock())


def _label(account: str, base: Path, name: str) -> str:
    return f"health:{account}:{base.name}:{name}"


def _empty_day() -> dict:
    return {"v": 1, "sources": [], "types": {}}


def _empty_state() -> dict:
    return {"v": 1, "device": None, "tz": None, "offset": 0, "changes": 0, "catalog": {}, "dirty": {}, "summaries": {}}


def _read(base: Path, key: bytes, account: str, name: str, empty) -> dict:
    """A file of the device, or its empty form if there is none. One this key cannot open is never overwritten: the
    event fails rather than lose what the file holds."""
    from .remote_accounts import _unseal

    path = base / name
    if not path.exists():
        return empty()
    blob = path.read_bytes()
    plain = _unseal(key, blob[len(MAGIC):], _label(account, base, name)) if blob.startswith(MAGIC) else None
    if plain is None:
        raise OSError(f"{base.name}/{name} cannot be opened with this memory's key")
    return json.loads(plain.decode("utf-8"))


def _write(base: Path, key: bytes, account: str, name: str, data: dict, into: Optional[Path] = None) -> None:
    """Seals a file of the device's folder base; into writes it elsewhere, still sealed as base's (adopt)."""
    from .remote_accounts import _seal

    place = into or base
    place.mkdir(parents=True, exist_ok=True)
    temporary = place / (name + ".tmp")
    plain = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    temporary.write_bytes(MAGIC + _seal(key, plain, _label(account, base, name)))
    os.chmod(temporary, 0o600)
    temporary.replace(place / name)


def _zone(state: dict):
    if state.get("tz"):
        try:
            return ZoneInfo(state["tz"])
        except (ZoneInfoNotFoundError, ValueError):
            pass
    return timezone(timedelta(minutes=-int(state.get("offset") or 0)))


def _utc_file(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).date().isoformat() + ".sealed"


def _local_day(epoch: int, zone) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).astimezone(zone).date().isoformat()


def _summary_day(named: str, start: int, end: int, zone) -> str:
    """The local day a sample counts on: its start, but a night's sleep counts on the day the person woke up."""
    return _local_day(end if named == SLEEP else start, zone)


def _bounds(day: str, zone) -> Tuple[int, int]:
    first = date.fromisoformat(day)
    begin = datetime.combine(first, time(0), tzinfo=zone)
    end = datetime.combine(first + timedelta(days=1), time(0), tzinfo=zone)
    return int(begin.timestamp()), int(end.timestamp())


def _files_between(begin: int, end: int) -> List[str]:
    """The UTC day files whose samples may start between begin and end."""
    names, moment = [], datetime.fromtimestamp(begin, timezone.utc).date()
    last = datetime.fromtimestamp(end, timezone.utc).date()
    while moment <= last:
        names.append(moment.isoformat() + ".sealed")
        moment += timedelta(days=1)
    return names


def _dirty(state: dict, day: str) -> None:
    state["dirty"][day] = state["changes"]


def add(folder: Path, key: bytes, account: str, client_id: str, batch: dict, *, device: str, offset: int) -> dict:
    """Keeps a batch: each sample once, in the file of the UTC day it started. The local days it touches wait for
    their summary, even those of samples already kept (a batch sent again after a failure finds its days waiting)."""
    base = Path(folder) / folder_name(client_id)
    with _lock(base):
        state = _read(base, key, account, STATE, _empty_state)
        known = state["catalog"].get(batch["type"])
        if known and (known["kind"], known["unit"]) != (batch["kind"], batch["unit"]):
            raise Bad(f"{batch['type']} is kept as {known['kind']} in {known['unit']}: send it the same way")
        state["device"], state["offset"] = device, offset
        state["tz"] = batch["tz"] or state.get("tz")
        state["changes"] += 1
        zone = _zone(state)
        by_file: Dict[str, List[list]] = {}
        for row in batch["samples"]:
            by_file.setdefault(_utc_file(row[1]), []).append(row)
            _dirty(state, _summary_day(batch["type"], row[1], row[2], zone))
        added = 0
        for name, rows in sorted(by_file.items()):
            day = _read(base, key, account, name, _empty_day)
            where = []
            for source in batch["sources"]:
                if source not in day["sources"]:
                    day["sources"].append(source)
                where.append(day["sources"].index(source))
            entry = day["types"].setdefault(batch["type"], {"kind": batch["kind"], "unit": batch["unit"],
                                                            "samples": {}})
            fresh = 0
            for uid, start, end, value, source, *extras in rows:
                if uid not in entry["samples"]:
                    entry["samples"][uid] = [start, end, value, where[source], *extras]
                    fresh += 1
            if fresh:
                _write(base, key, account, name, day)
                added += fresh
        catalog = state["catalog"].setdefault(batch["type"], {"kind": batch["kind"], "unit": batch["unit"],
                                                              "count": 0, "first": None, "last": None})
        catalog["count"] += added
        if added:
            starts = [row[1] for row in batch["samples"]]
            ends = [row[2] for row in batch["samples"]]
            catalog["first"] = min([catalog["first"]] + starts) if catalog["first"] is not None else min(starts)
            catalog["last"] = max([catalog["last"]] + ends) if catalog["last"] is not None else max(ends)
        _write(base, key, account, STATE, state)
        return {"added": added, "duplicates": len(batch["samples"]) - added}


def delete(folder: Path, key: bytes, account: str, client_id: str, batch: dict, now: float) -> dict:
    """Removes the UUIDs Apple Health no longer has. With its local day, a sample is looked for in the UTC files
    around it; without, in the last RECENT_DAYS days. One that is not found was never kept, or is already gone.

    A HealthKit UUID is one sample wherever it is: it goes from every device folder of the memory, also from the
    folders an earlier sign-in of the same iPhone left, which would otherwise keep showing it."""
    if not (Path(folder) / folder_name(client_id) / STATE).exists():
        return {"deleted": 0}
    today = datetime.fromtimestamp(now, timezone.utc).date()
    recent = [(today - timedelta(days=back)).isoformat() + ".sealed" for back in range(RECENT_DAYS)]
    wanted: Dict[str, set] = {}
    for uid, day in batch["deleted"]:
        if day:
            middle = date.fromisoformat(day)
            names = [(middle + timedelta(days=step)).isoformat() + ".sealed" for step in (-1, 0, 1)]
        else:
            names = recent
        for name in names:
            wanted.setdefault(name, set()).add(uid)
    removed: set = set()
    for base in _devices(folder):
        with _lock(base):
            if not (base / STATE).exists():
                continue
            state = _read(base, key, account, STATE, _empty_state)
            zone = _zone(state)
            state["changes"] += 1
            here: set = set()
            for name, uids in sorted(wanted.items()):
                if not (base / name).exists():
                    continue
                day = _read(base, key, account, name, _empty_day)
                entry = day["types"].get(batch["type"])
                gone = [uid for uid in uids - here if entry and uid in entry["samples"]]
                for uid in gone:
                    start, end = entry["samples"].pop(uid)[:2]
                    _dirty(state, _summary_day(batch["type"], start, end, zone))
                if gone:
                    if not entry["samples"]:
                        day["types"].pop(batch["type"])
                    _write(base, key, account, name, day)
                    here.update(gone)
            if here and batch["type"] in state["catalog"]:
                state["catalog"][batch["type"]]["count"] = max(0, state["catalog"][batch["type"]]["count"] - len(here))
            _write(base, key, account, STATE, state)
            removed |= here
    return {"deleted": len(removed)}


def adopt(folder: Path, key: bytes, account: str, previous: str, client_id: str) -> dict:
    """A new sign-in of the same iPhone goes on with its earlier sign-in's folder: what was sent stays once, and the
    iPhone keeps its place instead of sending the whole history again. Each file is sealed with its folder's name, so
    it is sealed again under the new one, into a folder beside it that takes the new name only when complete: a
    failure halfway leaves the earlier folder as it was, and the iPhone asks again. Only a sign-in that has sent
    nothing yet can adopt; the caller checks that the earlier one is this memory's and was the same device."""
    old, new = Path(folder) / folder_name(previous), Path(folder) / folder_name(client_id)
    if previous == client_id:
        return {"adopted": False}
    first, second = sorted((old, new), key=lambda path: path.name)
    with _lock(first), _lock(second):
        if not (old / STATE).exists() or (new / STATE).exists():
            return {"adopted": False}
        staging = Path(folder) / (new.name + ".adopting")
        shutil.rmtree(staging, ignore_errors=True)
        samples = 0
        for path in sorted(old.iterdir()):
            if not path.is_file() or not path.name.endswith(".sealed"):
                continue
            data = _read(old, key, account, path.name, _empty_day)
            if path.name == STATE:
                samples = sum(kept["count"] for kept in data["catalog"].values())
            _write(new, key, account, path.name, data, into=staging)
        shutil.rmtree(new, ignore_errors=True)  # a first batch that failed before its state: the iPhone sends it again
        staging.replace(new)
        shutil.rmtree(old, ignore_errors=True)
        return {"adopted": True, "samples": samples}


def erase(folder: Path, key: bytes, account: str, client_id: str, forget: Callable[[List[str]], None]) -> int:
    """Everything one device sent goes: first the memories of its day summaries (forget), since they say what is
    erased, then its samples and its state. If forgetting fails, nothing is deleted and the iPhone asks again. Gives
    back how many summaries went."""
    base = Path(folder) / folder_name(client_id)
    with _lock(base):
        summaries = []
        if (base / STATE).exists():
            summaries = [kept[0] for kept in _read(base, key, account, STATE, _empty_state)["summaries"].values()]
        forget(summaries)
        shutil.rmtree(base, ignore_errors=True)
        return len(summaries)


def forget_device(folder: Path, client_id: str) -> None:
    """A disconnected device's samples go with it; its day summaries are the person's memories and stay."""
    base = Path(folder) / folder_name(client_id)
    with _lock(base):
        shutil.rmtree(base, ignore_errors=True)


# A day in words.

def _collect(base: Path, key: bytes, account: str, day: str, zone) -> Dict[str, dict]:
    """What each type holds on one local day, by source: sums, means, sleep stages, workouts."""
    begin, end = _bounds(day, zone)
    found: Dict[str, dict] = {}
    for name in _files_between(begin - 2 * 86400, end):
        if not (base / name).exists():
            continue
        kept = _read(base, key, account, name, _empty_day)
        for named, entry in kept["types"].items():
            for start, stop, value, source, *extras in entry["samples"].values():
                moment = stop if named == SLEEP else start
                if not begin <= moment < end:
                    continue
                kind = found.setdefault(named, {"kind": entry["kind"], "unit": entry["unit"], "sources": {}})
                who = kept["sources"][source][0]
                each = kind["sources"].setdefault(who, {"n": 0, "sum": 0.0, "min": None, "max": None,
                                                        "seconds": 0, "stages": {}, "activities": {}, "extras": {}})
                each["n"] += 1
                each["sum"] += value
                each["min"] = value if each["min"] is None else min(each["min"], value)
                each["max"] = value if each["max"] is None else max(each["max"], value)
                each["seconds"] += stop - start
                if named == SLEEP:
                    stage = SLEEP_STAGES.get(int(value), "asleep")
                    each["stages"][stage] = each["stages"].get(stage, 0) + stop - start
                if entry["kind"] == "workout":
                    each["activities"][int(value)] = each["activities"].get(int(value), 0) + 1
                    for extra, number in (extras[0] if extras else {}).items():
                        each["extras"][extra] = each["extras"].get(extra, 0) + number
    return found


def _figure(lang: str, number: float, decimals: int = 2) -> str:
    text = f"{number:,.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{number:,.0f}"
    if lang == "es":
        text = text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return text


def _hours(lang: str, seconds: float) -> str:
    minutes = int(round(seconds / 60))
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def _label_of(lang: str, named: str) -> str:
    pair = LABELS.get(named)
    if pair:
        return pair[0] if lang == "es" else pair[1]
    return re.sub(r"^HK(Quantity|Category|Correlation)TypeIdentifier", "", named) or named


def _amount(lang: str, number: float, unit: Optional[str]) -> str:
    if unit == "m" and abs(number) >= 1000:
        return f"{_figure(lang, number / 1000)} km"
    shown = UNITS.get(unit or "", unit or "")
    decimals = 0 if unit in ("count", "kcal", "count/min") else 2
    return f"{_figure(lang, number, decimals)} {shown}".rstrip()


def _part(lang: str, named: str, kind: dict) -> str:
    """One type's line: each source on its own, never added to another."""
    es = lang == "es"
    pieces = []
    for who, each in sorted(kind["sources"].items()):
        if named == SLEEP:
            stages = each["stages"]
            asleep = sum(stages.get(stage, 0) for stage in ASLEEP)
            said = [f"{'dormido' if es else 'asleep'} {_hours(lang, asleep)}"] if asleep else []
            for stage, word in (("deep", ("profundo", "deep")), ("rem", ("REM", "REM")),
                                ("awake", ("despierto", "awake")), ("in_bed", ("en cama", "in bed"))):
                if stages.get(stage):
                    said.append(f"{word[0] if es else word[1]} {_hours(lang, stages[stage])}")
            pieces.append(f"{', '.join(said)} ({who})")
        elif kind["kind"] == "cumulative":
            pieces.append(f"{_amount(lang, each['sum'], kind['unit'])} ({who})")
        elif kind["kind"] == "discrete":
            mean = each["sum"] / each["n"]
            pieces.append(f"{'media' if es else 'mean'} {_amount(lang, mean, kind['unit'])}, "
                          f"{'mín.' if es else 'min'} {_amount(lang, each['min'], kind['unit'])}, "
                          f"{'máx.' if es else 'max'} {_amount(lang, each['max'], kind['unit'])} "
                          f"({each['n']} {'medidas' if es else 'readings'}, {who})")
        elif kind["kind"] == "workout":
            names = WORKOUTS["es" if es else "en"]
            sorts = ", ".join(f"{names.get(sort, ('tipo ' if es else 'type ') + str(sort))}"
                              + (f" ×{count}" if count > 1 else "") for sort, count in sorted(each["activities"].items()))
            said = f"{each['n']} ({sorts}), {_hours(lang, each['seconds'])}"
            if each["extras"].get("kcal"):
                said += f", {_figure(lang, each['extras']['kcal'], 0)} kcal"
            if each["extras"].get("m"):
                said += f", {_amount(lang, each['extras']['m'], 'm')}"
            pieces.append(f"{said} ({who})")
        else:
            pieces.append(f"{each['n']} {'registros' if es else 'records'}, {_hours(lang, each['seconds'])} ({who})")
    return f"{_label_of(lang, named)}: {'; '.join(pieces)}"


def sentence(lang: str, day: str, zone_name: str, device: str, found: Dict[str, dict]) -> Optional[str]:
    """The words of a day's memory: the types a person looks at most first, as many as fit in one memory."""
    if not found:
        return None
    es = lang == "es"
    stamp = date.fromisoformat(day)
    head = (f"Resumen de Apple Salud del {stamp:%d/%m/%Y} ({zone_name}), con los datos que envió {device}, por fuente: "
            if es else
            f"Apple Health summary for {stamp:%Y-%m-%d} ({zone_name}), from what {device} sent, by source: ")
    tail = (" Cada fuente va aparte: las que se solapan no se suman. Solo lo que envió el iPhone; un tipo que falta "
            "no es un cero." if es else
            " Each source is on its own: overlapping sources are not added up. Only what the iPhone sent; a missing "
            "type is not a zero.")
    order = [named for named in LABELS if named in found] + sorted(named for named in found if named not in LABELS)
    parts: List[str] = []
    for index, named in enumerate(order):
        line = _part(lang, named, found[named])
        left = len(order) - index - 1
        more = (f" Y {left} tipos más: el detalle está en health_samples." if es else
                f" And {left} more types: the detail is in health_samples.") if left else ""
        if len(head) + len(". ".join(parts + [line])) + 1 + len(more) + len(tail) > MAX_SUMMARY:
            left = len(order) - index
            more = (f" Y {left} tipos más: el detalle está en health_samples." if es else
                    f" And {left} more types: the detail is in health_samples.")
            return head + ". ".join(parts) + "." + more + tail
        parts.append(line)
    return head + ". ".join(parts) + "." + tail


def pending(folder: Path, key: bytes, account: str, client_id: str, lang: str, now: float,
            most: int = SUMMARIES_PER_SYNC) -> Tuple[List[dict], int]:
    """The closed local days changed since their summary, oldest first: at most most of them, each with its words
    (None when nothing is left of it) and the memory that summed it up before, and how many more wait."""
    base = Path(folder) / folder_name(client_id)
    with _lock(base):
        if not (base / STATE).exists():
            return [], 0
        state = _read(base, key, account, STATE, _empty_state)
        zone = _zone(state)
        zone_name = state.get("tz") or datetime.fromtimestamp(now, timezone.utc).astimezone(zone).strftime("UTC%z")
        today = datetime.fromtimestamp(now, timezone.utc).astimezone(zone).date().isoformat()
        closed = sorted(day for day in state["dirty"] if day < today)
        days = []
        for day in closed[:most]:
            words = sentence(lang, day, zone_name, state.get("device") or "INFINITO", _collect(base, key, account, day,
                                                                                               zone))
            begin, end = _bounds(day, zone)
            days.append({"day": day, "text": words, "change": state["dirty"][day],
                         "previous": (state["summaries"].get(day) or [None])[0],
                         "said_at": datetime.fromtimestamp(end - 1, timezone.utc).astimezone(zone).isoformat()})
        return days, len(closed) - len(days)


def summary_key(client_id: str, day: str, text: str) -> str:
    """A day summary's key in its memory: the same words for the same day are one memory, however often asked."""
    return hashlib.sha256(f"{client_id}\nphone.health\n{day}\n{text}".encode("utf-8")).hexdigest()[:32]


def summed(folder: Path, key: bytes, account: str, client_id: str, day: str, change: int,
           memory_id: Optional[str]) -> None:
    """A day's summary is written (memory_id, or None when nothing was left to say): it stops waiting, unless it
    changed again in the meantime."""
    base = Path(folder) / folder_name(client_id)
    with _lock(base):
        if not (base / STATE).exists():
            return
        state = _read(base, key, account, STATE, _empty_state)
        if state["dirty"].get(day) == change:
            state["dirty"].pop(day)
        if memory_id:
            state["summaries"][day] = [memory_id]
        else:
            state["summaries"].pop(day, None)
        _write(base, key, account, STATE, state)


# What an agent reads.

def _devices(folder: Path) -> List[Path]:
    return sorted(path for path in Path(folder).glob("health-*") if path.is_dir() and FOLDER.fullmatch(path.name))


def _stamp(epoch: int, zone) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).astimezone(zone).isoformat()


def _json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def types_report(folder: Path, key: bytes, account: str, lang: str = "en") -> str:
    """Which Apple Health types the memory holds, from each device's state: how many samples were kept and the times
    of the first and the last. A type is said once: when several folders hold it (an earlier sign-in of the same
    iPhone left its own), with the largest count of any of them and the earliest first and latest last."""
    merged: Dict[str, dict] = {}
    for base in _devices(folder):
        with _lock(base):
            if not (base / STATE).exists():
                continue
            state = _read(base, key, account, STATE, _empty_state)
        zone = _zone(state)
        for named, kept in state["catalog"].items():
            if not kept["count"]:
                continue
            seen = merged.setdefault(named, {"kind": kept["kind"], "unit": kept["unit"], "samples": 0, "devices": [],
                                             "first": None, "last": None, "zone": zone})
            seen["samples"] = max(seen["samples"], kept["count"])
            if state.get("device") not in seen["devices"]:
                seen["devices"].append(state.get("device"))
            if kept["first"] is not None and (seen["first"] is None or kept["first"] < seen["first"]):
                seen["first"] = kept["first"]
            if kept["last"] is not None and (seen["last"] is None or kept["last"] > seen["last"]):
                seen["last"], seen["zone"] = kept["last"], zone
    found = []
    for named, seen in sorted(merged.items()):
        zone = seen["zone"]
        found.append({"type": named, "label": _label_of(lang, named), "kind": seen["kind"], "unit": seen["unit"],
                      "samples": seen["samples"], "device": ", ".join(str(name) for name in seen["devices"]),
                      "first": _stamp(seen["first"], zone) if seen["first"] is not None else None,
                      "last": _stamp(seen["last"], zone) if seen["last"] is not None else None})
    return _json({"types": found, "coverage": COVERAGE})


def samples_page(folder: Path, key: bytes, account: str, named: str, day: str, tz: str = "UTC",
                 cursor: Optional[str] = None, page_size: int = PAGE_SIZE, max_chars: int = PAGE_CHARS,
                 lang: str = "en") -> str:
    """One type's samples that overlap a local day, oldest first, by pages: each with its times, value, unit,
    source and device. A cursor is valid while the day's samples stay the same."""
    if not isinstance(named, str) or not TYPE.fullmatch(named):
        return _json({"error": "type is a HealthKit type identifier, such as HKQuantityTypeIdentifierStepCount"})
    try:
        zone = ZoneInfo(tz or "UTC")
        if not isinstance(day, str) or not DAY.fullmatch(day):
            raise ValueError(day)
        date.fromisoformat(day)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return _json({"error": "day is YYYY-MM-DD and tz an IANA time zone name, such as Europe/Madrid"})
    size = min(max(int(page_size or PAGE_SIZE), 1), MAX_PAGE_SIZE)
    budget = min(max(int(max_chars or PAGE_CHARS), MIN_PAGE_CHARS), MAX_PAGE_CHARS)
    begin, end = _bounds(day, zone)
    items, units, sources, devices, seen = [], set(), {}, [], set()
    for base in _devices(folder):
        with _lock(base):
            if not (base / STATE).exists():
                continue
            device = _read(base, key, account, STATE, _empty_state).get("device")
            for name in _files_between(begin - MAX_SPAN_SECONDS, end):
                if not (base / name).exists():
                    continue
                kept = _read(base, key, account, name, _empty_day)
                entry = kept["types"].get(named)
                for uid, (start, stop, value, source, *extras) in (entry["samples"].items() if entry else ()):
                    if stop < begin or start >= end or (start == stop and not begin <= start < end):
                        continue
                    if uid in seen:  # the same sample in an earlier sign-in's folder: said once
                        continue
                    seen.add(uid)
                    who, bundle = kept["sources"][source]
                    sources[who] = bundle
                    units.add(entry["unit"])
                    if device not in devices:
                        devices.append(device)
                    item = {"id": uid, "start": _stamp(start, zone), "end": _stamp(stop, zone), "value": value,
                            "source": who, "device": device}
                    if named == SLEEP:
                        item["stage"] = SLEEP_STAGES.get(int(value), "asleep")
                    if extras:
                        item["extras"] = extras[0]
                    items.append(((start, stop, uid), item))
    items.sort(key=lambda pair: pair[0])
    if len(devices) <= 1:  # one iPhone: said once, at the top, so a page holds more samples
        for _, item in items:
            item.pop("device")
    snapshot = hashlib.sha256("\n".join(pair[1]["id"] for pair in items).encode("utf-8")).hexdigest()[:12]
    offset = 0
    if cursor:
        try:
            told = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
            offset = int(told["o"])
            if told["s"] != snapshot or not 0 <= offset <= len(items):
                raise ValueError
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            return _json({"error": "this cursor no longer matches the day's samples: start again without it"})
    page, used = [], 0
    for _, item in items[offset:offset + size]:
        cost = len(_json(item)) + 1
        if page and used + cost > budget - 1500:
            break
        page.append(item)
        used += cost
    following = offset + len(page)
    next_cursor = (base64.urlsafe_b64encode(_json({"o": following, "s": snapshot}).encode("utf-8")).decode("ascii")
                   if following < len(items) else None)
    return _json({"type": named, "label": _label_of(lang, named), "day": day, "tz": str(zone),
                  "unit": next(iter(units)) if len(units) == 1 else None, "sources": sources, "devices": devices,
                  "total": len(items), "items": page, "next_cursor": next_cursor, "coverage": COVERAGE})


TYPES_DESCRIPTION = ("List the Apple Health data types this person's iPhone has sent to their memory (phone.health): "
                     "for each, its HealthKit identifier, unit, how many samples are kept and the times of the first "
                     "and last. Read-only. Use it before health_samples to know what exists.")
SAMPLES_DESCRIPTION = ("Read one Apple Health type's samples for a calendar day (YYYY-MM-DD) in a time zone (IANA, such "
                       "as Europe/Madrid): every sample with its start, end, value, unit, source app and device, oldest "
                       "first, by pages (pass next_cursor to continue). Read-only. Sources overlap: never add values "
                       "of different sources together. A missing sample is not a zero.")
TOOL_HINTS = {"health_types": {"title": "Apple Health types", "readOnlyHint": True, "openWorldHint": False},
              "health_samples": {"title": "Apple Health samples", "readOnlyHint": True, "openWorldHint": False}}
