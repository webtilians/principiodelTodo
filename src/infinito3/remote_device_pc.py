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

Both are observed: the PC measured them. Which of them a device sends is the person's choice, one switch each in the
app and one capability each in its sign-in, and the person can switch either off on their Apps page.
"""
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

from .remote_devices import _lasting

# An episode is at least a minute and at most a day long: the app sums its own minutes up before it sends them.
MIN_SECONDS = 60
MAX_SECONDS = 24 * 3600
MAX_LABEL = 40
MAX_LABEL_WORDS = 4
LABEL = re.compile(r"\w[\w.&+-]*(?: [\w.&+-]+)*")

HELP = {
    "pc.activity": f"a pc.activity episode lasts 1 minute to 24 hours, says its minutes in use (a whole number, at most "
                   f"its length) and may name a label: a project's name, up to {MAX_LABEL_WORDS} words and {MAX_LABEL} "
                   f"characters of letters, digits and - _ . & +",
    "pc.resources": "a pc.resources episode lasts 1 minute to 24 hours and says the average cpu and ram used, and gpu "
                    "if the PC has one, each a whole percent from 0 to 100",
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


def read(lang: str, capability: str, payload: dict, begin: datetime, end: datetime,
         offset: int) -> Tuple[Optional[str], Optional[str]]:
    """The words of the memory of a PC episode and its project, or (None, None) if the server cannot read it."""
    if capability == "pc.activity":
        found = read_activity(payload, begin, end)
        return (activity_sentence(lang, found, begin, end, offset), found["label"]) if found else (None, None)
    if capability == "pc.resources":
        found = read_resources(payload, begin, end)
        return (resources_sentence(lang, found, begin, end, offset), None) if found else (None, None)
    return None, None
