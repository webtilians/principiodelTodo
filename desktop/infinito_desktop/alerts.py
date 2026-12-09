"""When to tell the person: only when a check gets worse, into a warning or a failure, and at most once a day for each.

A check that stays bad is not news, and «no lo sé» alone is not worth a notification: the icon's colour says it.
What it last saw is kept in the app's state file, so a restart does not tell the same thing again.

Except what costs something each day it lasts (DAILY): what waits to be sent is lost after waiting.MAX_DAYS, so it is
told once a day while it waits, and once more the day it turns into a failure. A session that failed on 05/12/2026 was
told once, and 159 events piled up behind it for days in silence.
"""
from typing import Dict, Iterable, List

from .checks import FAIL, RANK, WARN, Check

DAILY = {"waiting"}


def _told_as(check: Check) -> str:
    """Where told keeps the day: per check, or per check and state for the daily ones (warning and failure apart)."""
    return f"{check.key}:{check.state}" if check.key in DAILY else check.key


def due(checks: Iterable[Check], seen: Dict[str, str], told: Dict[str, str], today: str) -> List[Check]:
    """The checks to notify now. seen is each check's state at the last look, told the day each was last notified."""
    news = []
    for check in checks:
        before = seen.get(check.key)
        worse = before is None or RANK[check.state] > RANK.get(before, 0)
        if check.state in (WARN, FAIL) and (worse or check.key in DAILY) and told.get(_told_as(check)) != today:
            news.append(check)
    return news


def remember(checks: Iterable[Check], seen: Dict[str, str], told: Dict[str, str], notified: Iterable[Check],
             today: str) -> None:
    for check in checks:
        seen[check.key] = check.state
    for check in notified:
        told[_told_as(check)] = today
