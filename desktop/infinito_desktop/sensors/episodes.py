"""Minutes that count, joined into episodes: the one rule every passive sensor of the PC shares.

A sensor looks once a minute and says whether that minute counts (the PC was in use, or busy). Minutes that count join
into one episode while the gaps between them are shorter than MERGE_MINUTES; a longer gap, a sleep of the PC or a
pause ends it. An episode shorter than MIN_MINUTES is not worth a memory and goes, unsent; one is closed at
MAX_MINUTES, well inside the day the server takes (src/infinito3/remote_device_pc.py). An episode is a plain dict, so
the app can keep the one still open between two starts.
"""
from typing import Callable, List, Optional

MINUTE = 60
MIN_MINUTES = 15  # (proposal, dossier F4)
MERGE_MINUTES = 5  # (proposal, dossier F4)
MAX_MINUTES = 12 * 60
SLACK = 30  # a minute's look may come a little late: Tk's timers are not a clock


class Episodes:
    def __init__(self, open_: Optional[dict] = None, *, min_minutes: int = MIN_MINUTES,
                 merge_minutes: int = MERGE_MINUTES, max_minutes: int = MAX_MINUTES):
        self.open = dict(open_) if isinstance(open_, dict) and "start" in open_ else None
        self.min_minutes, self.merge_minutes, self.max_minutes = min_minutes, merge_minutes, max_minutes

    def long_enough(self, episode: dict) -> bool:
        return episode["minutes"] >= self.min_minutes

    def add(self, at: float, counts: bool, change: Optional[Callable[[dict, bool], None]] = None) -> List[dict]:
        """One minute's look, at the time it was taken; returns the episode it closed, if one is worth a memory.

        change is the sensor's own part (what it tallies for the episode), called while one is open."""
        closed = []
        if self.open is not None:
            too_late = at - self.open["last"] > self.merge_minutes * MINUTE + SLACK
            too_long = counts and at - self.open["start"] > self.max_minutes * MINUTE
            if too_late or too_long:
                closed.append(self.open)
                self.open = None
        if counts:
            if self.open is None:
                self.open = {"start": at - MINUTE, "last": at, "minutes": 0}
            self.open["minutes"] += 1
            self.open["last"] = at
        if self.open is not None and change is not None:
            change(self.open, counts)
        return [episode for episode in closed if self.long_enough(episode)]

    def close(self) -> List[dict]:
        """Ends the episode now (a pause, the app closing): it is kept if it is long enough."""
        episode, self.open = self.open, None
        return [episode] if episode is not None and self.long_enough(episode) else []
