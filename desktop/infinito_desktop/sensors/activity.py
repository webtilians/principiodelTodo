"""Sensors 1 and 2: whether the PC is in use (pc.activity) and, with the person's rules, on which project.

In use is measured with GetLastInputInfo, which says when a key or the mouse was last touched, never which: a minute
counts when something was touched since the look before. An episode («2 h y 10 min de 10:05 a 12:15») is one memory.
With the projects sensor on, each label that had MIN_MINUTES of that episode is one more memory, with its own minutes
and times: «1 h 40 min con el proyecto INFINITO en primer plano, de 10:05 a 12:15».
"""
import math
from typing import List, Optional

from .episodes import MINUTE, Episodes
from .events import episode_event

CAPABILITY = "pc.activity"


def in_use(idle_seconds: Optional[float], elapsed: float) -> bool:
    """Whether a key or the mouse was touched since the last look. What could not be read is never «in use»."""
    return idle_seconds is not None and 0 <= idle_seconds < max(elapsed, MINUTE)


def tally(label: Optional[str]):
    """The projects sensor's part of an episode: for each label, its first and last minute and how many."""
    def change(episode: dict, counts: bool) -> None:
        if counts and label:
            first, _, minutes = episode.setdefault("labels", {}).get(label, [episode["last"] - MINUTE, 0, 0])
            episode["labels"][label] = [first, episode["last"], minutes + 1]
    return change


def _minutes(minutes: int, begin: float, end: float) -> int:
    return max(1, min(minutes, math.ceil((end - begin) / MINUTE)))


def events(episode: dict, device_id: str, min_minutes: int, zone=None) -> List[dict]:
    """The episode as Device API events: how long the PC was in use, and each project that had enough of it."""
    found = [episode_event(CAPABILITY, episode["start"], episode["last"],
                           {"minutes": _minutes(episode["minutes"], episode["start"], episode["last"])}, device_id,
                           zone)]
    for label, (first, last, minutes) in sorted((episode.get("labels") or {}).items()):
        if minutes >= min_minutes:
            found.append(episode_event(CAPABILITY, first, last, {"minutes": _minutes(minutes, first, last),
                                                                 "label": label}, device_id, zone))
    return found


class Activity:
    def __init__(self, open_: Optional[dict] = None, **limits):
        self.episodes = Episodes(open_, **limits)

    def look(self, at: float, idle_seconds: Optional[float], elapsed: float, label: Optional[str] = None) -> List[dict]:
        return self.episodes.add(at, in_use(idle_seconds, elapsed), tally(label))
