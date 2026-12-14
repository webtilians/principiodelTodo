"""DEV1a: isolated SQLite read-only bridge, constrained Spanish extraction.

Trust grants are external, not derived from text or memory metadata. This
research adapter is not a production authorization boundary or atomic snapshot.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Callable, Mapping, Optional, Tuple

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from infinito3.types import MemoryRecord, MemoryStatus
from observatory.mam_unified_contract import Claim, Original, Resolution, Scope, resolve


_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_CLOCK = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})"
_VALUE = r"[\w-]+"
_ASSERT = re.compile(rf"Vigente desde (?P<clock>{_CLOCK}): (?P<value>{_VALUE})")
_REPLACE = re.compile(rf"Sustituye (?P<target>{_UUID}) desde (?P<clock>{_CLOCK}): (?P<value>{_VALUE})")
_REVOKE = re.compile(rf"Revoca (?P<target>{_UUID}) desde (?P<clock>{_CLOCK})")


@dataclass(frozen=True)
class Grant:
    scope: Scope
    authorized: bool
    authority_verified: bool
    # The trusted fixture/caller must identify proposals; no approval is inferred.
    proposal: bool = False


@dataclass(frozen=True)
class Candidate:
    original: Original
    claim: Claim


@dataclass(frozen=True)
class Retrieval:
    resolution: Resolution
    selected_ids: Tuple[str, ...]
    directed_calls: int


def extract(record: MemoryRecord, grant: Grant, scope: Scope) -> Optional[Candidate]:
    """Parse only the frozen grammar, never free-text semantic claims."""
    if (
        record.status != MemoryStatus.ACTIVE or grant.scope != scope
        or not grant.authorized or not grant.authority_verified or grant.proposal
        or record.metadata.get("kind") == "proposal"
    ):
        return None
    for action, pattern in (("assert", _ASSERT), ("replace", _REPLACE), ("revoke", _REVOKE)):
        match = pattern.fullmatch(record.content)
        if match is None:
            continue
        fields = match.groupdict()
        try:
            effective = datetime.fromisoformat(fields["clock"].replace("Z", "+00:00"))
        except ValueError:
            return None
        received = record.created_at
        if received.utcoffset() is None:
            received = received.replace(tzinfo=timezone.utc)
        original = Original(record.id, scope, record.content, True, True)
        claim = Claim(
            record.id, scope, action, fields.get("value"), fields.get("target"),
            received, effective, 0, len(record.content), record.content,
            True, True,
        )
        return Candidate(original, claim)
    return None


def retrieve(
    store: SQLiteCognitiveMemoryStore,
    query: str,
    scope: Scope,
    grants: Mapping[str, Grant],
    *,
    as_of: datetime,
    known_at: datetime,
    directed: bool = False,
    extractor: Callable[[MemoryRecord, Grant, Scope], Optional[Candidate]] = extract,
) -> Retrieval:
    """Compare equal output budgets. Never certify coverage from retrieval.

    extractor is trusted research code, not an untrusted proposal provider.
    Its output must still bind to the fresh original and external grant.
    """
    def fresh(key: str) -> Optional[Candidate]:
        grant = grants.get(key)
        if (grant is None or not grant.authorized or grant.scope != scope
                or not grant.authority_verified or grant.proposal):
            return None
        record = store.get(key)
        if (record is None or record.status != MemoryStatus.ACTIVE
                or record.metadata.get("kind") == "proposal"):
            return None
        candidate = extractor(record, grant, scope)
        if candidate is None:
            return None
        if (candidate.original != Original(key, scope, record.content, True, True)
                or candidate.claim.key != key or candidate.claim.scope != scope):
            return None
        return candidate

    ranked = store.search(query, top_k=2, record_access=False)
    candidates = []
    for record in ranked:
        candidate = fresh(record.id)
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
    calls = 0

    # Never displace a second eligible claim, even when it competes with the
    # anchor. An absent/invalid slot is the only room for expansion.
    if directed and len(candidates) == 1:
        anchor = candidates[0].claim
        calls = 1
        if anchor.target:
            addition = fresh(anchor.target)
            if addition is not None and addition.claim.action != "revoke":
                candidates.append(addition)
        else:
            for hit in store.search(anchor.key, top_k=5, record_access=False):
                addition = fresh(hit.id)
                if addition is not None and addition.claim.target == anchor.key:
                    candidates.append(addition)
                    break

    # Re-read before resolution and reject a changed source, trust or status.
    # This is not a transaction spanning the ranking and output.
    current = []
    for previous in candidates:
        candidate = fresh(previous.claim.key)
        if candidate == previous:
            current.append(candidate)
    selected = tuple(c.claim.key for c in current)
    result = resolve(
        [c.claim for c in current], {c.original.key: c.original for c in current},
        scope, as_of=as_of, known_at=known_at, coverage_certified=False,
        evidence_limit=2,
    )
    return Retrieval(result, selected, calls)
