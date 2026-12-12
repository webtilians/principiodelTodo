"""People Memory: explicit user-confirmed labels, never biometric identification.

Records live in the existing per-account sealed memory and use its purge/backup
lifecycle. A person ID is a social reference, never an access credential.
"""
import json
import unicodedata
from datetime import datetime, timezone

from .types import MemoryKind, MemoryRecord, SafetyLevel
from .visual_memory import REF

PROJECT = "People Memory"
SCHEMA = "people_memory_v1"
MAX_PEOPLE = 500
MAX_TAGS = 10000


def report(**data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def error(reason):
    return report(status="error", reason=reason)


def _records(memory):
    return memory.store.all()


def _is(record, kind):
    return record.metadata.get("people_schema") == SCHEMA and record.metadata.get("people_type") == kind


def _name(value):
    if not isinstance(value, str) or any(unicodedata.category(c).startswith("C") for c in value):
        return None
    value = " ".join(unicodedata.normalize("NFC", value).split())
    return value if 1 <= len(value) <= 100 else None


def _key(value):
    return unicodedata.normalize("NFKC", value).casefold()


def _make(memory, text, kind, author, **fields):
    metadata = dict(people_schema=SCHEMA, people_type=kind, project=PROJECT,
                    kind="fact", source="User-confirmed People Memory label",
                    said_at=datetime.now(timezone.utc).isoformat(), **fields)
    if author:
        metadata["author"] = author
    return memory.store.add(MemoryRecord(content=text, kind=MemoryKind.SEMANTIC,
                                         importance=0.9, metadata=metadata), alone=True)


def create(memory, name, author=None):
    name = _name(name)
    if not name or memory.engine.safety_filter.inspect(name).level == SafetyLevel.FORBIDDEN:
        return error("invalid_name")
    people = [r for r in _records(memory) if _is(r, "person")]
    for person in people:
        if _key(person.metadata["display_name"]) == _key(name):
            return report(status="ok", person_id=person.id, name=person.metadata["display_name"], existing=True)
    if len(people) >= MAX_PEOPLE:
        return error("people_limit")
    record = _make(memory, f"People Memory: persona conocida {name}.", "person", author, display_name=name)
    return report(status="ok", person_id=record.id, name=name, existing=False)


def _photo(record):
    m = record.metadata
    obs = m.get("device_observation")
    if (m.get("origin") == "observed" and m.get("event") and isinstance(obs, dict)
            and obs.get("capability") == "phone.photos"):
        match = REF.match(record.content)
        try:
            when = datetime.fromisoformat(obs["observed_to"])
            if match and when.tzinfo is not None:
                return {"ref": match[1], "created_at": when.isoformat(),
                        "key": match[1] + ":" + when.astimezone(timezone.utc).isoformat()}
        except (ValueError, KeyError, TypeError):
            pass
    if m.get("photo"):
        return {"ref": None, "created_at": None, "key": record.id}
    return None


def tag(memory, person_id, photo_memory_id, author=None):
    records = _records(memory)
    active = {r.id: r for r in records}
    person = active.get(person_id)
    if person is None or not _is(person, "person"):
        return error("unknown_person")
    photo = active.get(photo_memory_id)
    info = _photo(photo) if photo is not None else None
    if not info:
        return error("unknown_photo")
    tags = [r for r in records if _is(r, "tag")]
    for r in tags:
        if (r.metadata.get("person_id") == person_id and r.metadata.get("photo_key") == info["key"]
                and r.metadata.get("photo_memory_id") in active):
            return report(status="ok", tag_id=r.id, existing=True)
    if len(tags) >= MAX_TAGS:
        return error("tag_limit")
    # Keep one exact persistent reference, not a transient request ref or image bytes.
    name = person.metadata["display_name"]
    record = _make(memory, f"People Memory: {name} aparece en una fotografía según etiqueta confirmada por el usuario.",
                   "tag", author, person_id=person_id, photo_memory_id=photo_memory_id,
                   photo_key=info["key"])
    return report(status="ok", tag_id=record.id, existing=False)


def search(memory, person_id=None, offset=0, limit=20):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 50:
        return error("invalid_page")
    records = _records(memory)
    active = {r.id: r for r in records}
    if person_id is None:
        items = [{"person_id": r.id, "name": r.metadata["display_name"]} for r in records if _is(r, "person")]
        items.sort(key=lambda i: (_key(i["name"]), i["person_id"]))
    else:
        person = active.get(person_id)
        if person is None or not _is(person, "person"):
            return error("unknown_person")
        items = []
        for r in records:
            if not _is(r, "tag") or r.metadata.get("person_id") != person_id:
                continue
            photo = active.get(r.metadata.get("photo_memory_id"))
            info = _photo(photo) if photo is not None else None
            if info:
                items.append(dict(tag_id=r.id, photo_memory_id=photo.id, ref=info["ref"],
                                  created_at=info["created_at"], has_photo=bool(photo.metadata.get("photo")),
                                  evidence="user_confirmed_label"))
        items.sort(key=lambda i: (i["created_at"] or "", i["tag_id"]))
    end = offset + limit
    return report(status="ok", records=items[offset:end], total=len(items),
                  next_offset=end if end < len(items) else None,
                  notice="Only explicit labels; not facial identification or access authorization.")
