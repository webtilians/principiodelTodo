"""Read-only, bounded Spanish pair detection with trusted context."""
from dataclasses import dataclass
from datetime import date, datetime, timezone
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
    ("hour", "confirmed", rf"(?:el horario que vale es el de|el horario confirmado es a|la hora confirmada es a) las (?P<v>{_HOUR_RE})(?: de la (?P<part>mañana|tarde|noche))?"),
    ("hour", "start", rf"(?P<neg>no )?empezamos a las (?P<v>{_HOUR_RE})(?: de la (?P<part>mañana|tarde|noche))?"),
    ("location", "start", r"el turno (?P<neg>no )?(?:empieza|arranca) en (?P<v>(?:el )?almacén|(?:la )?recepción|(?:la )?sala norte|(?:la )?sala sur)(?:, como quedamos|, sin excepciones)?"),
    ("door", "opening", rf"el (?P<day>{_DAYS}) (?:la puerta que abrimos es la|solo se abre la) de (?P<v>arriba|abajo)"),
    ("medium", "delivery", r"la entrega (?P<neg>no )?es (?P<v>papel|digital)"),
    ("medium", "version", r"la última versión se entrega en (?P<v>papel|digital)"),
    ("medium", "delivery", r"la entrega es (?P<v>digital); no se acepta papel"),
]
_PATTERNS = tuple((name, predicate, re.compile(pattern + r"\.?", re.IGNORECASE))
                  for name, predicate, pattern in _PATTERNS)


# Development-only, single-clause 24-hour schedule claims. A time on its own
# is not a predicate; the same named subject and phase must be explicit.
_CLOCK = r"(?P<v>(?:[01]?[0-9]|2[0-3]):[0-5][0-9])"
_NOUN = r"[a-záéíóúüñ]+(?: [a-záéíóúüñ]+){0,9}"
_CLOCK_PATTERNS = tuple((predicate, re.compile(pattern + r" a las " + _CLOCK + r"(?: h(?:oras)?)?\.?", re.IGNORECASE))
                        for predicate, pattern in (
    ("departure", r"(?P<subject>(?:el|la) " + _NOUN + r") sal(?:e|drá)"),
    ("departure-noun", r"(?P<subject>la salida de(?:l)? " + _NOUN + r") (?:es|será)"),
    ("start", r"(?P<subject>(?:el|la) " + _NOUN + r") (?:empieza|empezará|comienza|comenzará|arranca|arrancará)"),
))
_CLOCK_SUBJECT_EXCLUSIONS = frozenset(
    "aunque antes después entre quizá quizás provisional previsto prevista previstos previstas "
    "supuesto estimado estimada tentativo tentativa no ni nunca y o u si según pero que".split()
)


_MONTHS = {m: n for n, m in enumerate(
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(), 1
)}
_DATE_VALUE = (r"(?P<v>(?P<day>[0-9]{1,2}) de (?P<month>" + "|".join(_MONTHS) +
               r")(?: de (?P<year>[0-9]{4}))?)")
_DATE_SUBJECT = r"(?P<subject>" + _NOUN + r")"
_DATE_PATTERNS = tuple((predicate, re.compile(prefix + " el " + _DATE_VALUE + r"\.?", re.IGNORECASE))
                       for predicate, prefix in (
    ("performance", r"la actuación de " + _DATE_SUBJECT + r" (?:es|será)"),
    ("performance", _DATE_SUBJECT + r" (?:actúa|actuará)"),
    ("show", _DATE_SUBJECT + r" se (?:representa|representará)"),
    ("show", r"la (?:nueva )?función de " + _DATE_SUBJECT + r" (?:es|será)"),
    ("deadline", r"la fecha límite de " + _DATE_SUBJECT + r" (?:es|será)"),
))
_DATE_SUBJECT_EXCLUSIONS = _CLOCK_SUBJECT_EXCLUSIONS | frozenset(
    "posible probablemente podría acaso tentativamente".split()
)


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
    asserted: bool
    statement: Span


@dataclass(frozen=True)
class VisibleConflict:
    citations: tuple[Citation, Citation]


@dataclass(frozen=True)
class _Parsed:
    field: str
    predicate: str
    value: str
    cues: dict[str, str]
    citation: Citation


def _parse(rid: str, text: str) -> _Parsed | None:
    for field, predicate, regex in _PATTERNS:
        m = regex.fullmatch(text)
        if m:
            span = Span(*m.span("v"), m["v"])
            key = span.text.casefold().removeprefix("el ").removeprefix("la ")
            groups = m.groupdict()
            cues = {k: v.casefold() for k, v in groups.items() if k not in {"v", "neg"} and v}
            citation = Citation(rid, span, not bool(groups.get("neg")), Span(0, len(text), text))
            return _Parsed(field, predicate, key, cues, citation)
    for predicate, regex in _CLOCK_PATTERNS:
        m = regex.fullmatch(text)
        if not m:
            continue
        subject = m["subject"].casefold()
        if _CLOCK_SUBJECT_EXCLUSIONS.intersection(subject.split()):
            continue
        hour, minute = map(int, m["v"].split(":"))
        span = Span(*m.span("v"), m["v"])
        citation = Citation(rid, span, True, Span(0, len(text), text))
        return _Parsed("hour", "clock-" + predicate, f"{hour:02d}:{minute:02d}", {"subject": subject}, citation)
    for predicate, regex in _DATE_PATTERNS:
        m = regex.fullmatch(text)
        if not m:
            continue
        subject = m["subject"].casefold()
        if _DATE_SUBJECT_EXCLUSIONS.intersection(subject.split()):
            continue
        has_year = m["year"] is not None
        try:
            # 2000 permits a yearless leap day for validation, not as a claimed year.
            parsed = date(int(m["year"]) if has_year else 2000, _MONTHS[m["month"].casefold()], int(m["day"]))
        except ValueError:
            continue
        span = Span(*m.span("v"), m["v"])
        citation = Citation(rid, span, True, Span(0, len(text), text))
        cues = {"subject": subject, "granularity": "ymd" if has_year else "md"}
        return _Parsed("date", "date-" + predicate, parsed.isoformat(), cues, citation)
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
    left, right = (_parse(rid, text) for rid, text in zip(ids, original, strict=True))
    if left is None or right is None or left.field != a.field or right.field != a.field:
        return None
    if left.cues != right.cues or left.predicate != right.predicate:
        return None
    if left.citation.asserted and right.citation.asserted:
        if left.value == right.value:
            return None
    elif (left.citation.asserted == right.citation.asserted
          or left.value != right.value):
        return None
    # Fresh evidence only. This is not a transaction or a coverage certificate.
    if tuple(fresh(rid) for rid in ids) != original:
        return None
    return VisibleConflict((left.citation, right.citation))
