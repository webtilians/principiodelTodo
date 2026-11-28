"""Sensor 3: how busy the PC was (pc.resources), summed up by episode, never a sample on its own.

Once a minute the app reads how much of the CPU was busy since the look before (GetSystemTimes) and how much of the
RAM is in use (GlobalMemoryStatusEx). A minute counts when the CPU was at BUSY_CPU or more, or the RAM at BUSY_RAM or
more; an episode of those minutes is one memory with the averages of every minute from its first to its last:
«Mi PC usó de media el 90 % de la CPU y el 70 % de la RAM, entre las 22:00 y las 23:30». The GPU is left out for now:
reading it with nvidia-smi may wake the graphics card of a laptop that had put it to sleep [verificar].
"""
from typing import List, Optional, Tuple

from .episodes import Episodes
from .events import episode_event

CAPABILITY = "pc.resources"
BUSY_CPU = 50  # (proposal)
BUSY_RAM = 85  # (proposal)


def cpu_percent(before: Optional[Tuple[int, int, int]], after: Optional[Tuple[int, int, int]]) -> Optional[float]:
    """The CPU busy between two readings of (idle, kernel, user) times; kernel includes idle, as Windows gives them."""
    if not before or not after:
        return None
    idle, total = after[0] - before[0], (after[1] - before[1]) + (after[2] - before[2])
    if total <= 0 or idle < 0:
        return None
    return max(0.0, min(100.0, 100.0 * (1 - idle / total)))


def busy(cpu: Optional[float], ram: Optional[float]) -> bool:
    """Whether a minute counts. What could not be read is never «busy»."""
    return cpu is not None and ram is not None and (cpu >= BUSY_CPU or ram >= BUSY_RAM)


def sums(cpu: Optional[float], ram: Optional[float]):
    """Every minute of an open episode adds to its sums; the minute that counts marks how far they go."""
    def change(episode: dict, counts: bool) -> None:
        total = episode.setdefault("sum", [0.0, 0.0, 0])
        if cpu is not None and ram is not None:
            total[0], total[1], total[2] = total[0] + cpu, total[1] + ram, total[2] + 1
        if counts:
            episode["kept"] = list(total)
    return change


def events(episode: dict, device_id: str, zone=None) -> List[dict]:
    cpu, ram, count = episode.get("kept") or [0.0, 0.0, 0]
    if not count:
        return []
    payload = {"cpu": max(0, min(100, round(cpu / count))), "ram": max(0, min(100, round(ram / count)))}
    return [episode_event(CAPABILITY, episode["start"], episode["last"], payload, device_id, zone)]


class Resources:
    def __init__(self, open_: Optional[dict] = None, **limits):
        self.episodes = Episodes(open_, **limits)

    def look(self, at: float, cpu: Optional[float], ram: Optional[float]) -> List[dict]:
        return self.episodes.add(at, busy(cpu, ram), sums(cpu, ram))
