"""Read-only, bounded Spanish pair detection with trusted context."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from collections.abc import Mapping
import re

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from infinito3.types import MemoryStatus
from observatory.mam_es_correction_candidates import Span

_HOURS = dict(zip("una dos tres cuatro cinco seis siete ocho nueve diez once doce".split(), range(1, 13)))
_HOUR_RE = "|".join(_HOURS)
_DAYS = "lunes|martes|miércoles|jueves|viernes|sábado|domingo"
_PATTERNS = [
    ("hour", rf"(?:(?:el horario que vale es el de|el horario confirmado es a|la hora confirmada es a|empezamos a) las) (?P<v>{_HOUR_RE})(?: de la (?P<part>mañana|tarde|noche))?"),
    ("location", r"el turno (?:empieza|arranca) en (?P<v>(?:el )?almacén|(?:la )?recepción|(?:la )?sala norte|(?:la )?sala sur)(?:, como quedamos|, sin excepciones)?"),
    ("door", rf"el (?P<day>{_DAYS}) (?:la puerta que abrimos es la|solo se abre la) de (?P<v>arriba|abajo)"),
    ("medium", r"la (?:última versión se entrega en|entrega es) (?P<v>papel|digital)"),
    ("medium", r"la entrega es (?P<v>digital); no se acepta papel"),
]
_PATTERNS = tuple((name, re.compile(pattern + r"\.?", re.IGNORECASE)) for name, pattern in _PATTERNS)


@dataclass(frozen=True)
class Context:
    # Each field must come from the trusted caller, not from either memory's text.
    scope: tuple[str, str, str]
    slot: str  # canonical occurrence ID, not a series or display label
    field: str  # mutually exclusive attribute, not a list that can have many values
    start: datetime
    end: datetime
    authorized: bool
    authority_verified: bool
    proposal: bool = False


@dataclass(frozen=True)
class Receipt:
    # Produced and verified by the trusted caller, never read from memory metadata.
    scope: tuple[str, str, str]
    memory_id: str
    content_sha256: str
    received_at: datetime


@dataclass(frozen=True)
class Citation:
    memory_id: str
    value: Span


@dataclass(frozen=True)
class VisibleConflict:
    citations: tuple[Citation, Citation]


def _parse(text):
    for field, regex in _PATTERNS:
        m = regex.fullmatch(text)
        if m:
            span = Span(*m.span("v"), m["v"])
            key = span.text.casefold().removeprefix("el ").removeprefix("la ")
            cue = {k: v.casefold() for k, v in m.groupdict().items() if k != "v" and v}
            return field, key, cue, span
    return None


def detect_pair(
    store: SQLiteCognitiveMemoryStore, scope: tuple[str, str, str],
    ids: tuple[str, str], contexts: dict[str, Context], *, as_of: datetime, known_at: datetime,
    receipts: Mapping[str, Receipt],
) -> VisibleConflict | None:
    """Return a proven conflict, or no detection (not proof of no conflict)."""
    if ids[0] == ids[1] or as_of.utcoffset() is None or known_at.utcoffset() is None:
        return None
    as_of = as_of.astimezone(timezone.utc)
    known_at = known_at.astimezone(timezone.utc)
    a, b = (contexts.get(rid) for rid in ids)
    if a is None or b is None or not a.slot:
        return None
    for context in (a, b):
        if (context.scope != scope or not context.authorized or not context.authority_verified
                or context.proposal or context.start.utcoffset() is None or context.end.utcoffset() is None):
            return None
        # Distinct half-open windows may both apply; compare instants, not wall times.
        if not context.start.astimezone(timezone.utc) <= as_of < context.end.astimezone(timezone.utc):
            return None
    if (a.slot, a.field) != (b.slot, b.field):
        return None

    def fresh(rid):
        row = store.get(rid)
        if row is None or row.status != MemoryStatus.ACTIVE or row.metadata.get("kind") == "proposal":
            return None
        receipt = receipts.get(rid)
        if (receipt is None or receipt.scope != scope or receipt.memory_id != rid
                or receipt.received_at.utcoffset() is None
                or receipt.received_at.astimezone(timezone.utc) > known_at
                or receipt.content_sha256 != sha256(row.content.encode("utf-8")).hexdigest()):
            return None
        return row.content

    original = tuple(fresh(rid) for rid in ids)
    if any(text is None for text in original):
        return None
    left, right = map(_parse, original)
    if left is None or right is None or left[0] != a.field or right[0] != a.field:
        return None
    if left[1] == right[1] or left[2] != right[2]:
        return None
    # Fresh evidence only. This is not a transaction or a coverage certificate.
    if tuple(fresh(rid) for rid in ids) != original:
        return None
    return VisibleConflict((Citation(ids[0], left[3]), Citation(ids[1], right[3])))
