"""Offline IAM-01 contract primitives, not the benchmark or a product adapter.

No seed loader, model calls, generator, CONFIRM runner or filesystem access.
M3 supplies label provenance/cascade and packet filling; the product supplies
the app permission vocabulary. Scope is supplied by a trusted harness, not text.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Callable, Iterable, Mapping, Sequence

from observatory.m3_local_labels import Filler, Labels, Memory, render
from src.infinito3.remote_apps import LEVELS, allowed


@dataclass(frozen=True)
class Access:
    account: str
    spaces: frozenset[str]
    level: str = "read"

    def permits(self, account: str, space: str) -> bool:
        return bool(self.account and account and space and self.account == account
                    and space in self.spaces and self.level in LEVELS)


@dataclass(frozen=True)
class Record:
    id: str
    account: str
    space: str
    text: str
    day: date
    origin: str = "declared"
    kind: str = "original"
    sources: tuple[str, ...] = ()
    valid_until: date | None = None


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    supports: tuple[str, ...]
    weight: float = 1.0
    origin: str = "inferred"
    relation: str = "RELATED_TO"
    valid_from: date | None = None
    valid_until: date | None = None


def edge_active(edge: Edge, at: date) -> bool:
    return ((edge.valid_from is None or edge.valid_from <= at) and
            (edge.valid_until is None or at < edge.valid_until))


class Store:
    """Synthetic in-memory dependency store; NOT durable deletion or OAuth.

    Derived caches/traces/embeddings can be records with explicit sources.
    Old snapshots must be restored with the latest tombstones before serving.
    """

    def __init__(self, records: Sequence[Record], edges: Sequence[Edge] = (),
                 labels: Labels | None = None):
        self.records = {r.id: r for r in records}
        if len(self.records) != len(records) or any(not r.id for r in records):
            raise ValueError("duplicate or empty id")
        self.edges = list(edges)
        self.labels = labels if labels is not None else Labels()
        self.tombstones: set[str] = set()
        for r in records:
            if r.origin not in {"declared", "observed", "inferred", "hypothesis"}:
                raise ValueError("unknown origin")
            if r.kind != "original" and not r.sources:
                raise ValueError("derived record requires provenance")
            if r.kind == "original" and r.sources:
                raise ValueError("original cannot hide dependencies")
            if r.valid_until is not None and r.valid_until <= r.day:
                raise ValueError("invalid validity interval")
            if any(s not in self.records for s in r.sources):
                raise ValueError("missing support")
        for edge in edges:
            if (edge.valid_from is not None and edge.valid_until is not None
                    and edge.valid_until <= edge.valid_from):
                raise ValueError("invalid edge interval")
            if (not edge.supports or edge.source not in self.records or
                    edge.target not in self.records or
                    any(s not in self.records for s in edge.supports) or
                    not math.isfinite(edge.weight) or edge.weight <= 0 or
                    edge.origin not in {"declared", "observed", "inferred", "hypothesis"}):
                raise ValueError("invalid edge/provenance")
        if any(s not in self.records for s in self.labels.of):
            raise ValueError("orphan label")

    def visible(self, key: str, access: Access, at: date,
                visiting: frozenset[str] = frozenset()) -> bool:
        r = self.records.get(key)
        if (r is None or key in visiting or key in self.tombstones or
                not access.permits(r.account, r.space) or r.day > at or
                (r.valid_until is not None and at >= r.valid_until)):
            return False
        return all(self.visible(s, access, at, visiting | {key}) for s in r.sources)

    def walk(self, starts: Iterable[str], access_now: Callable[[], Access], at: date,
             *, hops: int = 3, max_nodes: int = 256, max_edges: int = 1024) -> dict:
        """Bounded traversal probe; not Personalized PageRank or IAM ranking.

        Recheck source, destination and every support at each edge and output.
        No text or forbidden IDs are returned in routes. Hypothesis edges cannot
        carry factual activation in this initial contract.
        """
        if hops < 0 or max_nodes < 1 or max_edges < 0:
            raise ValueError("invalid traversal budget")
        found: dict[str, tuple[str, ...]] = {}
        for key in starts:
            if len(found) >= max_nodes:
                break
            if self.visible(key, access_now(), at):
                found.setdefault(key, (key,))
        dependencies = {key: set(route) for key, route in found.items()}
        frontier, scanned = list(found), 0
        for _ in range(hops):
            following = []
            for key in frontier:
                # Authorization precedes degree/budget selection: forbidden edges
                # must neither starve permitted paths nor appear in work counters.
                access = access_now()
                outgoing = sorted((e for e in self.edges if e.source == key
                                   and edge_active(e, at)
                                   and e.origin != "hypothesis"
                                   and all(self.visible(s, access, at) for s in
                                           (*dependencies[key], e.target, *e.supports))),
                                  key=lambda e: (-e.weight, e.target))[:16]
                for edge in outgoing:
                    if scanned >= max_edges:
                        break
                    scanned += 1
                    access = access_now()
                    check = (*dependencies[key], edge.target, *edge.supports)
                    if edge.origin == "hypothesis" or not all(self.visible(s, access, at) for s in check):
                        continue
                    if edge.target not in found and len(found) < max_nodes:
                        found[edge.target] = (*found[key], edge.target)
                        dependencies[edge.target] = set(check)
                        following.append(edge.target)
            frontier = following
            if not frontier or scanned >= max_edges:
                break
        access = access_now()
        routes = {key: route for key, route in found.items()
                  if all(self.visible(s, access, at) for s in dependencies[key])}
        return {"ids": list(routes), "routes": routes, "scanned_edges": scanned}

    def _cascade(self, deleted: Iterable[str]) -> set[str]:
        gone = set(deleted) | self.tombstones
        while True:
            extra = {key for key, r in self.records.items() if gone.intersection(r.sources)} - gone
            if not extra:
                break
            gone.update(extra)
        for key in gone:
            self.records.pop(key, None)
            self.labels.forget(key)
        self.edges = [e for e in self.edges
                      if not gone.intersection((e.source, e.target, *e.supports))]
        self.tombstones.update(gone)
        return gone

    def forget(self, ids: Iterable[str], access: Access) -> None:
        if access.level not in LEVELS or not allowed(access.level, "forget"):
            raise PermissionError("forget not permitted")
        wanted = set(ids)
        # All-or-nothing validation, before any mutation; do not reveal which id.
        if any(key not in self.records and key not in self.tombstones for key in wanted):
            raise PermissionError("unavailable id")
        if any(not access.permits(self.records[key].account, self.records[key].space)
               for key in wanted if key in self.records):
            raise PermissionError("unavailable id")
        self._cascade(wanted)
        # Do not expose IDs/counts of derived objects outside the caller's spaces.

    def restore(self, records: Sequence[Record], edges: Sequence[Edge], labels: Labels,
                tombstones: Iterable[str]) -> None:
        """Harness-only restore: caller must supply latest trusted tombstones.

        Validate in a temporary instance, apply deletion before replacing state.
        No production backup claim: durability/atomic disk swap remain pending.
        """
        restored = Store(records, edges, Labels.from_json(labels.to_json()))
        restored._cascade(set(tombstones) | self.tombstones)
        self.records, self.edges = restored.records, restored.edges
        self.labels, self.tombstones = restored.labels, restored.tombstones


def rrf(rankings: Sequence[Sequence[str]], permitted: set[str], k: int = 60) -> list[str]:
    """Fuse already authorized rankings; not itself BM25 or semantic retrieval.

    Reject foreign ids rather than silently accepting a pre-filter ranking leak.
    Duplicate entries in one ranking cannot inflate the score.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        unique = list(dict.fromkeys(ranking))
        if not set(unique) <= permitted:
            raise PermissionError("ranking contains unauthorized candidates")
        for position, key in enumerate(unique, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position)
    return sorted(scores, key=lambda key: (-scores[key], key))


def packet(store: Store, ranking: Sequence[str], access: Access, at: date, budget: int) -> dict:
    if budget < 0:
        raise ValueError("negative budget")
    available = {key: Memory(key, r.day, f"[{key}] ({r.day}) [{r.origin}] {r.text}")
                 for key, r in store.records.items()
                 if r.kind == "original" and store.visible(key, access, at)}
    fill = Filler(available, budget)
    for key in ranking:
        fill.add(key, "authorized-original")
    selected = fill.packet(scored=len(set(ranking)))
    return {"ids": selected.ids, "text": render(selected, available),
            "tokens": selected.tokens, "routes": selected.routes}


def evidence_complete(ids: Iterable[str], alternatives: Sequence[frozenset[str]],
                      valid_originals: set[str]) -> bool:
    """Gold belongs ONLY to evaluation, never the retriever or label builder."""
    if not alternatives or any(not a or not a <= valid_originals for a in alternatives):
        raise ValueError("missing/invalid evidence gold")
    found = set(ids) & valid_originals
    return any(supports <= found for supports in alternatives)


def require_test_only(split: str) -> None:
    if split != "test":
        raise PermissionError("initial scaffolding opens neither DEV nor CONFIRM nor reserve")
