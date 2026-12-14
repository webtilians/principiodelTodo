"""DEV1b: conservative natural Spanish subset, not general entailment.

A proposal source is untrusted. A separately implemented rule boundary is
the only promotion path. The default proposer uses the same rules locally:
its results are contract checks, not independent model evidence.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re
from typing import Callable, Optional

from infinito3.types import MemoryRecord, MemoryStatus
from observatory.mam_sqlite_dev1 import Candidate, Grant, extract
from observatory.mam_unified_contract import Claim, Original, Scope


_MONTHS = {name: n for n, name in enumerate(
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(), 1)}
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_DATE = (
    r"(?P<day>[0-9]{1,2}) de (?P<month>" + "|".join(_MONTHS) +
    r") de (?P<year>[0-9]{4}) a las (?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}) "
    r"(?P<zone>UTC|[+-](?:0[0-9]|1[0-3]):[0-5][0-9]|[+-]14:00)"
)
_VALUE = r"«(?P<value>[^«»\r\n]{1,100})»"
_ACTIONS = (
    ("assert", rf"(?:queda confirmada|se confirma) la opción {_VALUE}"),
    ("replace", rf"(?:se sustituye|se reemplaza) la decisión (?P<target>{_UUID}) por {_VALUE}"),
    ("revoke", rf"(?:queda revocada|se cancela) la decisión (?P<target>{_UUID})"),
)
_PATTERNS = tuple(
    (action, re.compile(pattern, re.IGNORECASE))
    for action, phrase in _ACTIONS
    for pattern in (
        rf"(?:a partir del|desde el) {_DATE}, {phrase}\.?",
        rf"{phrase} desde el {_DATE}\.?",
    )
)
# A restricted literal value, not a clause, negation, or conditional.
_WORDS = re.compile(r"[\w-]+(?: [\w-]+){0,5}")
_VETO = {"si", "salvo", "excepto", "cuando", "aunque", "pero", "no", "quizá", "quizás", "pendiente"}


@dataclass(frozen=True)
class Proposal:
    action: str
    value: Optional[str]
    target: Optional[str]
    effective: datetime
    start: int
    end: int
    excerpt: str


Proposer = Callable[[str], Optional[Proposal]]


def parse_explicit(text: str) -> Optional[Proposal]:
    """Full-source matching; reject ambiguity and unsupported date semantics."""
    for action, pattern in _PATTERNS:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        fields = match.groupdict()
        value = fields.get("value")
        if value is not None and (
            _WORDS.fullmatch(value) is None
            or set(value.casefold().split()) & _VETO
        ):
            return None
        zone = fields["zone"].upper()
        offset = timedelta()
        if zone != "UTC":
            offset = timedelta(hours=int(zone[1:3]), minutes=int(zone[4:6]))
            if zone.startswith("-"):
                offset = -offset
        try:
            effective = datetime(
                int(fields["year"]), _MONTHS[fields["month"].lower()],
                int(fields["day"]), int(fields["hour"]), int(fields["minute"]),
                tzinfo=timezone(offset),
            ).astimezone(timezone.utc)
        except ValueError:
            return None
        target = fields.get("target")
        return Proposal(action, value, target.lower() if target else None,
                        effective, 0, len(text), text)
    return None


def verify(record: MemoryRecord, grant: Grant, scope: Scope,
           proposed: Optional[Proposal]) -> Optional[Candidate]:
    """Reject model claims that merely quote an original but misread it."""
    if (
        record.status != MemoryStatus.ACTIVE or grant.scope != scope
        or not grant.authorized or not grant.authority_verified or grant.proposal
        or record.metadata.get("kind") == "proposal"
        or not isinstance(proposed, Proposal)
        or not isinstance(proposed.effective, datetime)
        or proposed.effective.utcoffset() is None
    ):
        return None
    expected = parse_explicit(record.content)
    if expected is None or proposed != expected:
        return None
    received = record.created_at
    if received.utcoffset() is None:
        received = received.replace(tzinfo=timezone.utc)
    original = Original(record.id, scope, record.content, True, True)
    claim = Claim(
        record.id, scope, expected.action, expected.value, expected.target,
        received, expected.effective, expected.start, expected.end,
        expected.excerpt, True, True,
    )
    return Candidate(original, claim)


def extract_natural(record: MemoryRecord, grant: Grant, scope: Scope,
                    *, proposer: Proposer = parse_explicit) -> Optional[Candidate]:
    """Filter before passing any text to a proposal provider, then reverify."""
    if (
        record.status != MemoryStatus.ACTIVE or grant.scope != scope
        or not grant.authorized or not grant.authority_verified or grant.proposal
        or record.metadata.get("kind") == "proposal"
    ):
        return None
    return verify(record, grant, scope, proposer(record.content))


def extract_combined(record: MemoryRecord, grant: Grant, scope: Scope) -> Optional[Candidate]:
    """Strict DEV1a fallback stays available; no existing default is changed."""
    return extract(record, grant, scope) or extract_natural(record, grant, scope)
