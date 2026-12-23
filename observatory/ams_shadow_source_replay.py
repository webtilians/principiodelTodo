"""Offline context selection on one hybrid snapshot. No storage mutations."""
from dataclasses import dataclass
from typing import Mapping, Tuple

from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryStatus


@dataclass(frozen=True)
class Grant:
    scope: str
    authorized: bool = True
    # (authenticated source, event, revision); explicit trusted research input.
    # This never comes from the MemoryRecord's app-supplied metadata.
    verified_origin: Tuple[str, str, str] | None = None


def compare(
    store: SQLiteCognitiveMemoryStore, query: str, scope: str,
    grants: Mapping[str, Grant], *, byte_budget: int = 160, candidate_limit: int = 8,
) -> dict[str, tuple[str, ...]]:
    """One ranking and fresh admissibility checks, all arms with equal budgets."""
    if type(candidate_limit) is not int or not 1 <= candidate_limit <= 16:
        raise ValueError("diagnostic candidate limit must be within 1–16")
    ranked = store.search(query, top_k=candidate_limit, record_access=False)
    candidates = []
    for old in ranked:
        grant = grants.get(old.id)
        if grant is None or not grant.authorized or grant.scope != scope:
            continue
        row = store.get(old.id)
        if row is None or row.status != MemoryStatus.ACTIVE or row.content != old.content:
            continue
        candidates.append((row.id, row.content.encode("utf-8"), grant))

    output = {}
    for arm in ("plain", "text_only", "verified_replay"):
        seen = set()
        ids = []
        used = 0
        for key, content, grant in candidates:
            fingerprint = None
            if arm == "text_only":
                fingerprint = content
            elif arm == "verified_replay" and grant.verified_origin and all(grant.verified_origin):
                fingerprint = (grant.scope, grant.verified_origin, content)
            if fingerprint is not None and fingerprint in seen:
                continue
            if used + len(content) > byte_budget:
                continue
            if fingerprint is not None:
                seen.add(fingerprint)
            ids.append(key)
            used += len(content)
            if len(ids) == 2:
                break
        output[arm] = tuple(ids)
    return output
