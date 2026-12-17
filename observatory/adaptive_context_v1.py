"""Offline S0 only. Input is a complete, pre-screened synthetic snapshot.
IDs are immutable within an account. Rebuild after every change, never cache.
"""
import json
import re
from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass(frozen=True)
class Record:
    id: str
    account: str
    layer: str
    topic: str
    text: str
    event: int
    known: int
    sources: tuple[str, ...] = ()
    active: bool = True


@dataclass(frozen=True)
class Packet:
    rendered: str
    tokens: int
    ids: tuple[str, ...]


def _visible(rows, account, cutoff):
    if not account:
        raise ValueError("account required")
    index = {}
    for row in rows:
        if row.account != account:
            continue
        if not row.id or row.id in index:
            raise ValueError("missing or duplicate ID")
        index[row.id] = row

    # Resolve from leaves. Cycles and dangling references never become ready.
    ready = {}
    pending = [r for r in index.values() if r.active
               and max(r.event, r.known) <= cutoff]
    while pending:
        before = len(ready)
        for row in pending:
            if row.layer in ("work", "summary") and not row.sources:
                continue
            if all(key in ready for key in row.sources):
                ready[row.id] = row
        if len(ready) == before:
            break
        pending = [r for r in pending if r.id not in ready]
    return ready


def resolve(rows, account, cutoff, key):
    """Revalidate against the latest snapshot even for previously issued IDs."""
    return _visible(rows, account, cutoff).get(key)


def _words(text):
    return set(re.findall(r"\w+", text.casefold()))


def build(rows: Iterable[Record], *, account: str, cutoff: int, query: str,
          arm: str, count: Callable[[str], int], budget: int = 2000) -> Packet:
    """Compare B/C/D. The caller supplies the tokenizer and prior work records."""
    if arm not in ("B", "C", "D") or not 0 <= budget <= 2000:
        raise ValueError("invalid arm or budget")
    visible = _visible(rows, account, cutoff)
    ordered = sorted(visible.values(), key=lambda r: (-r.event, -r.known, r.id))
    words = _words(query)
    resume = bool(words & {"continúa", "continua", "seguimos", "continuamos",
                           "retoma", "resume", "continue"})
    topics = {}
    for r in ordered:
        if r.topic and r.layer in ("topic", "current", "summary"):
            topics.setdefault(r.topic, r)
    matches = {t for t in topics if _words(t) & words}
    if not matches and resume:
        latest = next((r.topic for r in ordered
                       if r.layer == "current" and r.topic in topics), None)
        if latest:
            matches.add(latest)

    groups = {k: [] for k in ("identity", "current", "map", "topic")}
    for r in ordered:
        if r.layer == "work":
            if arm != "D" or not resume or r.topic not in matches:
                continue
            group = "current"
        elif r.layer == "summary":
            group = "topic"
        elif r.layer in ("identity", "current", "topic"):
            group = r.layer
        else:
            continue  # deep originals available only via resolve
        if group == "topic" and r.topic not in matches:
            continue
        if group == "current" and matches and r.topic not in matches:
            continue
        groups[group].append(r)

    groups["current"].sort(key=lambda r: r.layer != "work")
    groups["topic"].sort(key=lambda r: -len(words & _words(r.text)))
    if arm != "B":
        groups["map"] = sorted(topics.values(), key=lambda r: r.topic not in matches)

    weights = (300, 500, 0, 1200)
    if arm != "B":
        weights = (300, 500, 400, 800)
        if resume:
            weights = (200, 900, 300, 600)
        elif not matches:
            weights = (300, 900, 800, 0)

    def render(items):
        return json.dumps({"untrusted_memory_data": items}, ensure_ascii=False,
                          separators=(",", ":"))

    items = []
    ids = []
    overhead = count(render([]))
    if overhead > budget:
        return Packet("", 0, ())
    spare = []
    for (group, records), weight in zip(groups.items(), weights):
        start = count(render(items))
        limit = start + (budget - overhead) * weight // 2000
        for r in records:
            entry = dict(layer="map" if group == "map" else r.layer,
                         topic=r.topic, id=r.id, sources=r.sources)
            if group != "map":
                entry["text"] = r.text
            if count(render(items + [entry])) <= min(limit, budget):
                items.append(entry)
                ids.append(r.id)
            elif arm != "B":
                spare.append((group, entry))
    # Spend unused capacity on relevant evidence before expanding the index.
    priority = ["current", "topic", "identity", "map"] if resume else [
        "topic", "current", "identity", "map"]
    for _, entry in sorted(spare, key=lambda pair: priority.index(pair[0])):
        if count(render(items + [entry])) <= budget:
            items.append(entry)
            ids.append(entry["id"])
    payload = render(items)
    return Packet(payload, count(payload), tuple(dict.fromkeys(ids)))
