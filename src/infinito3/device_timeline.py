"""Read-only, paginated day view of geographic observations in an authorized personal store.

The memory remains the source of truth. No new location database, derived copies, geocoding,
or model calls. Forgotten/superseded memories disappear with the existing store semantics.
"""
import bisect
import hashlib
import json
import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import memory_access

GEO = {"phone.place", "phone.track", "phone.visit"}
LEGACY_LABELS = {
    "phone.place": ("ubicación", "location"),
    "phone.track": ("GPS", "GPS"),
    "phone.visit": ("visitas detectadas por el sistema", "system-detected visits"),
}
COVERAGE = ("Only saved geographic observations in this personal memory. No evidence of continuous tracking; "
            "missing events may reflect delayed delivery, disabled sensors or missing coverage. "
            "Historical records without intervals are selected by their known end time only.")


def _json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _instant(value) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone(timezone.utc) if stamp.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _legacy_capability(meta: dict) -> Optional[str]:
    # Only use a server-authored source AND a device event, never a user/model's
    # free-text assertion. Legacy records have no trusted interval to reconstruct.
    author = meta.get("author")
    if not isinstance(author, str) or not author:
        return None
    for cap, (es, en) in LEGACY_LABELS.items():
        if meta.get("source") in (f"observado por {author} ({es})", f"observed by {author} ({en})"):
            return cap
    return None


def _observation(record):
    meta = record.metadata
    if meta.get("origin") != "observed" or not meta.get("event"):
        return None
    data = meta.get("device_observation")
    if isinstance(data, dict):
        cap = data.get("capability")
        if not isinstance(cap, str) or cap not in GEO:
            return None
        begin, end = _instant(data.get("observed_from")), _instant(data.get("observed_to"))
        if begin is None or end is None or end < begin:
            return None
        return cap, begin, end, "interval"
    cap = _legacy_capability(meta)
    end = _instant(meta.get("said_at"))
    if cap and end:
        return cap, None, end, "end_only"
    return None


def _union_seconds(intervals):
    """Elapsed seconds of a union of UTC intervals; repeated/overlapping spans count once."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    start, end = ordered[0]
    elapsed = timedelta()
    for left, right in ordered[1:]:
        if left <= end:
            end = max(end, right)
        else:
            elapsed += end - start
            start, end = left, right
    return (elapsed + end - start).total_seconds()


def _day_summary(found, lower, upper):
    """Aggregate the whole matching snapshot, never just a page. An interval is not a GPS trace.

    Do not infer motion, a person's presence, missing visits or activities from the length
    of a sensor session. Do not add visit and trip durations when they overlap.
    """
    counts = {cap: 0 for cap in sorted(GEO)}
    spans = {cap: [] for cap in sorted(GEO)}
    for _, _, _, item in found:
        cap = item["capability"]
        counts[cap] += 1
        if cap == "phone.place" or item["time_precision"] != "interval":
            continue
        begin = _instant(item["observed_from"])
        end = _instant(item["observed_to"])
        if begin is None or end is None:
            continue
        start, stop = max(begin, lower), min(end, upper)
        if stop > start:
            spans[cap].append((start, stop))
    visit = _union_seconds(spans["phone.visit"])
    trip = _union_seconds(spans["phone.track"])
    combined = _union_seconds(spans["phone.visit"] + spans["phone.track"])
    day_seconds = (upper - lower).total_seconds()
    return {
        "scope": "all_matching_records",
        "counts": counts,
        "civil_day_seconds": day_seconds,
        "visit_interval_seconds": visit,
        "trip_interval_seconds": trip,
        "visit_trip_overlap_seconds": visit + trip - combined,
        "union_interval_seconds": combined,
        "seconds_outside_known_intervals": day_seconds - combined,
        "interpretation": ("Intervals are estimated sensor sessions, not proof of movement or presence. "
                           "Point observations and end-only history add no duration. "
                           "Outside intervals is unknown, not inactivity; includes any future part of the day. "
                           "Use all record pages and memory IDs before drawing conclusions.")
    }


def read_day(store, day: str, tz: str = "UTC", cursor: Optional[str] = None,
             page_size: int = 20, max_chars: int = 16_000) -> str:
    """Bounded JSON. The cursor is invalidated by changes to visible matching records."""
    def error(reason, **details):
        return _json({"status": "error", "reason": reason, "records": [], "next_cursor": None, **details})

    if type(page_size) is not int or not 1 <= page_size <= memory_access.PAGE_MAX_SIZE:
        return error("invalid_page_size")
    if type(max_chars) is not int or not 1000 <= max_chars <= memory_access.PAGE_MAX_CHARS:
        return error("invalid_max_chars")
    try:
        parsed = date.fromisoformat(day)
        if parsed.isoformat() != day:
            return error("invalid_day")
        following = parsed + timedelta(days=1)
    except (TypeError, ValueError, OverflowError):
        return error("invalid_day")
    try:
        zone = timezone.utc if tz == "UTC" else ZoneInfo(tz)
        lower = datetime.combine(parsed, time.min, tzinfo=zone).astimezone(timezone.utc)
        upper = datetime.combine(following, time.min, tzinfo=zone).astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError, ZoneInfoNotFoundError):
        return error("invalid_timezone")

    found = []
    photos = []
    for record in store.all():
        # A photo timestamp is not a GPS fix. Only link visible memories at query time so that
        # forgetting either side or receiving a delayed visit needs no rewrite of the other side.
        meta = record.metadata
        data = meta.get("device_observation")
        if (isinstance(data, dict) and data.get("capability") == "phone.photos"
                and meta.get("origin") == "observed" and meta.get("event")):
            stamp = _instant(data.get("observed_to"))
            if stamp and lower <= stamp < upper:
                photos.append((stamp, record.id))
            continue
        observation = _observation(record)
        if not observation:
            continue
        cap, begin, end, precision = observation
        # The day is half-open; a point at midnight belongs to the new day,
        # whereas an interval ending at midnight belongs to the previous day.
        if begin is None or begin == end:
            matches = lower <= end < upper
        else:
            matches = begin < upper and end > lower
        if not matches:
            continue
        item = {"memory_id": record.id, "capability": cap, "origin": "observed",
                "observed_from": begin.astimezone(zone).isoformat() if begin else None,
                "observed_to": end.astimezone(zone).isoformat(),
                "time_precision": precision, "source": str(record.metadata.get("source") or ""),
                "author": str(record.metadata.get("author") or ""),
                "content": record.content}
        found.append((begin or end, end, record.id, item))
    if photos:
        photos.sort()
        times = [stamp for stamp, _ in photos]
        for start, end, _, item in found:
            if item["time_precision"] != "interval" or item["capability"] not in ("phone.track", "phone.visit"):
                continue
            left, right = bisect.bisect_left(times, start), bisect.bisect_left(times, end)
            if right > left:
                item["coincident_photos"] = {
                    "basis": "creation time only, not evidence of presence",
                    "total": right - left,
                    "memory_ids": [key for _, key in photos[left:min(right, left + 10)]]}
    found.sort(key=lambda item: item[:3])
    records = [item[3] for item in found]
    total = len(records)
    summary = _day_summary(found, lower, upper)
    # Include the derived view in the snapshot; a cursor cannot silently cross a report-version change.
    snapshot = hashlib.sha256(_json({"day": day, "tz": tz, "records": records,
                                    "day_summary": summary}).encode("utf-8")).hexdigest()
    offset = 0
    if cursor is not None:
        match = re.fullmatch(r"d1:([0-9]{1,12}):([0-9a-f]{64})", cursor)
        if not match:
            return error("invalid_cursor")
        if match[2] != snapshot:
            return error("snapshot_changed", restart_required=True, total=total)
        offset = int(match[1])
        if offset > total:
            return error("invalid_cursor")

    def page(stop):
        return _json({"status": "ok", "day": day, "timezone": tz,
                      "day_start": lower.astimezone(zone).isoformat(), "day_end": upper.astimezone(zone).isoformat(),
                      "total": total, "returned": stop - offset, "offset": offset,
                      "legacy_end_only_total": sum(item["time_precision"] == "end_only" for item in records),
                      "has_more": stop < total, "snapshot": snapshot,
                      "next_cursor": f"d1:{stop}:{snapshot}" if stop < total else None,
                      "coverage": COVERAGE, "day_summary": summary, "records": records[offset:stop],
                      "notice": memory_access.NOTICE})
    stop = min(offset + page_size, total)
    while stop > offset:
        result = page(stop)
        if len(result) <= max_chars:
            return result
        stop -= 1
    if offset == total:
        result = page(offset)
        if len(result) <= max_chars:
            return result
        return error("summary_exceeds_budget", total=total, offset=offset,
                     required_chars=len(result), retry_cursor=cursor)
    return error("record_exceeds_budget", total=total, offset=offset,
                 required_chars=len(page(offset + 1)), retry_cursor=cursor)
