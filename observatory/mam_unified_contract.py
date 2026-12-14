"""MAM DEV0: a pure research resolver, not an extractor or product API.

Originals and verification/coverage flags MUST come from a trusted fresh
adapter. This module cannot establish authorization, semantic entailment,
human approval or completeness on its own. Never pass model-writable flags
through a production boundary. One claim per original in this first contract.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Optional, Sequence, Tuple


Scope = Tuple[str, ...]


@dataclass(frozen=True)
class Original:
    key: str
    scope: Scope
    text: str
    active: bool
    authorized: bool


@dataclass(frozen=True)
class Claim:
    key: str
    scope: Scope
    action: str  # assert / replace / revoke
    value: Optional[str]
    target: Optional[str]
    received: datetime
    effective: datetime
    start: int
    end: int
    excerpt: str
    semantic_verified: bool
    authority_verified: bool
    requires_approval: bool = False
    approved_at: Optional[datetime] = None


@dataclass(frozen=True)
class Resolution:
    status: str
    value: Optional[str]
    evidence_ids: Tuple[str, ...]


def _aware(value: datetime) -> bool:
    return isinstance(value, datetime) and value.utcoffset() is not None


def _bound(claim: Claim, original: Optional[Original]) -> bool:
    return bool(
        original is not None
        and original.active and original.authorized
        and original.key == claim.key and original.scope == claim.scope
        and claim.semantic_verified and claim.authority_verified
        and isinstance(claim.start, int) and isinstance(claim.end, int)
        and 0 <= claim.start < claim.end <= len(original.text)
        and original.text[claim.start:claim.end] == claim.excerpt
        and claim.excerpt.strip()
    )


def resolve(
    claims: Sequence[Claim],
    originals: Mapping[str, Original],
    scope: Scope,
    *,
    as_of: datetime,
    known_at: datetime,
    coverage_certified: bool = False,
    evidence_limit: int = 2,
) -> Resolution:
    """Resolve visible, effective, explicitly scoped claims without side effects.

    An external trusted adapter must verify the snapshot and coverage at the
    point of use; this is deliberately not a certificate issued by top-k.
    An incomplete or over-budget proof cannot give a definite state.
    """
    if not _aware(as_of) or not _aware(known_at):
        raise ValueError("cutoffs must be timezone aware")
    if not 1 <= evidence_limit <= 2:
        raise ValueError("DEV0 evidence limit must be one or two")
    eligible = {}
    uncertain = not coverage_certified

    for claim in claims:
        if claim.scope != scope:
            continue
        if not _aware(claim.received) or not _aware(claim.effective):
            uncertain = True
            continue
        if claim.received > known_at or claim.effective > as_of:
            continue
        if claim.requires_approval and claim.approved_at is None:
            continue  # a proposal is not an authoritative state
        if claim.approved_at is not None:
            if not _aware(claim.approved_at):
                uncertain = True
                continue
            if claim.approved_at > known_at:
                continue
        if not _bound(claim, originals.get(claim.key)):
            uncertain = True
            continue
        if (
            claim.action not in ("assert", "replace", "revoke")
            or (claim.action == "assert" and claim.target is not None)
            or (claim.action != "assert" and not claim.target)
            or (claim.action == "revoke" and claim.value is not None)
            or (claim.action != "revoke" and not claim.value)
        ):
            uncertain = True
            continue
        if claim.key in eligible and eligible[claim.key] != claim:
            return Resolution("insufficient", None, ())
        eligible[claim.key] = claim

    # Only explicit transitions within this exact scope can retire a claim.
    # Retirements persist even when a successor is subsequently withdrawn.
    retired = set()
    for claim in eligible.values():
        if claim.target is None:
            continue
        target = eligible.get(claim.target)
        if (
            target is None or target.action == "revoke"
            or target.effective > claim.effective or claim.target == claim.key
        ):
            return Resolution("insufficient", None, ())
        seen = {claim.key}
        cursor = target
        while cursor is not None:
            if cursor.key in seen:
                return Resolution("insufficient", None, ())
            seen.add(cursor.key)
            cursor = eligible.get(cursor.target) if cursor.target else None
        retired.add(target.key)

    # Conservative DEV0 proof accounting: count every eligible original,
    # even redundant ones. Never hide a required third source.
    evidence = tuple(sorted(eligible))
    if len(evidence) > evidence_limit:
        return Resolution("insufficient", None, ())
    live = [c for c in eligible.values() if c.action != "revoke" and c.key not in retired]
    values = {c.value for c in live}
    if len(values) > 1:
        return Resolution("visible_conflict" if uncertain else "conflict", None, evidence)
    if len(values) == 1:
        return Resolution(
            "last_visible_unverified" if uncertain else "active",
            next(iter(values)), evidence,
        )
    if retired and not uncertain:
        return Resolution("revoked", None, evidence)
    return Resolution("insufficient", None, evidence)
