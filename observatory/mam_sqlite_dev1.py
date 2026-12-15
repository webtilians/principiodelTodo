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
    guarded_successors: bool = False,
    candidate_limit: int = 2,
    reverse_query_by_text: bool = False,
    check_siblings_when_full: bool = False,
    extractor: Callable[[MemoryRecord, Grant, Scope], Optional[Candidate]] = extract,
) -> Retrieval:
    """Compare equal output budgets. Never certify coverage from retrieval.

    extractor is trusted research code, not an untrusted proposal provider.
    Its output must still bind to the fresh original and external grant.
    guarded_successors is an opt-in DEV2 diagnostic, not a change to the original arm.
    """
    if guarded_successors and (as_of.utcoffset() is None or known_at.utcoffset() is None):
        raise ValueError("cutoffs must be timezone aware")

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

    def visible_at_cutoffs(claim: Claim) -> bool:
        return bool(
            claim.effective.utcoffset() is not None and claim.received.utcoffset() is not None
            and claim.effective <= as_of and claim.received <= known_at
        )

    if type(candidate_limit) is not int or not 2 <= candidate_limit <= 8:
        raise ValueError("diagnostic candidate limit must be within 2–8")
    ranked = store.search(query, top_k=candidate_limit, record_access=False)
    candidates = []
    for record in ranked:
        candidate = fresh(record.id)
        if (candidate is not None and candidate not in candidates
                and (not guarded_successors or visible_at_cutoffs(candidate.claim))):
            candidates.append(candidate)
            if len(candidates) == 2:
                break
    calls = 0
    ambiguous = False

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
            visible = []
            reverse_query = candidates[0].original.text if reverse_query_by_text else anchor.key
            for hit in store.search(reverse_query, top_k=5, record_access=False):
                addition = fresh(hit.id)
                if addition is None or addition.claim.target != anchor.key:
                    continue
                if not guarded_successors:
                    candidates.append(addition)
                    break
                if visible_at_cutoffs(addition.claim) and addition not in visible:
                    visible.append(addition)
            if guarded_successors and len(visible) == 1:
                candidates.append(visible[0])
            elif guarded_successors and len(visible) > 1:
                # The anchor plus multiple successors cannot fit the evidence cap.
                # This means observed ambiguity, never a full conflict certificate.
                ambiguous = True

    if directed and guarded_successors and check_siblings_when_full and calls == 0 and len(candidates) == 2:
        # A visible root and its child fill the evidence slots, but do not
        # establish that the child is the only effective, known successor.
        roots = [c for c in candidates if c.claim.action == "assert"]
        if len(roots) == 1:
            root = roots[0]
            current = next(c for c in candidates if c != root)
            if current.claim.target == root.claim.key:
                calls = 1
                probe = root.original.text if reverse_query_by_text else root.claim.key
                for hit in store.search(probe, top_k=5, record_access=False):
                    sibling = fresh(hit.id)
                    if (sibling is None or sibling.claim.target != root.claim.key
                            or not visible_at_cutoffs(sibling.claim)):
                        continue
                    if (sibling.claim.action, sibling.claim.value) != (current.claim.action, current.claim.value):
                        ambiguous = True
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
    if ambiguous:
        return Retrieval(Resolution("insufficient", None, ()), (), calls)
    return Retrieval(result, selected, calls)
