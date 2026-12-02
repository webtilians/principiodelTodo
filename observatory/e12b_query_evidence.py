"""E12-B1/B2 offline contracts: query hints and structural evidence review.

Not a retrieval engine, semantic entailment judge, authorization layer or product
adapter. Only trusted, freshly authorized source records may be passed in.
No model calls, filesystem, network, persistent state or benchmark partitions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
import unicodedata
from typing import Sequence


def _normal(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c))


_UUID = re.compile(r"(?<![\w-])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![\w-])", re.I)
_NUM_REF = re.compile(r"\b(pr|pull\s+request|issue|ticket)\s*#?\s*(\d{1,12})(?![\w-])")
_KEY = re.compile(r"(?<![\w-])[A-Z]{2,12}-[0-9]{1,9}(?![\w-])")
_ISO = re.compile(r"(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])")
_RELATIVE = r"\b(?:ayer|hoy|manana|anoche|yesterday|today|tomorrow|last\s+(?:week|month|year)|(?:ultima|pasada)\s+semana|(?:ultimo|pasado)\s+mes)\b"
_TEMPORAL = r"\b(?:cronologia|timeline|evolucion|historico|historica|history|cuando|when|desde|hasta|entre|as\s+of|before|after|between|since|until|a\s+fecha\s+de|a\s+partir\s+de|antes\s+de|despues\s+de)\b"
_FACET_PATTERNS = (
    ("state", r"\b(?:estado|status|situacion\s+actual|current\s+state|como\s+(?:va|esta)|what\s+is\s+the\s+status)\b"),
    ("pending", r"\b(?:pendientes?|pending|outstanding|que\s+falta|whats?\s+left|what\s+remains)\b"),
    ("outcome", r"\b(?:resultados?|outcomes?|results?|conclusiones?|findings)\b"),
    ("decision", r"\b(?:decisiones?|decisions?|acuerdos?|agreements?|que\s+acordamos|what\s+did\s+we\s+agree)\b"),
    ("proposal", r"\b(?:propuestas?|proposals?|ideas?\s+propuestas)\b"),
    ("document", r"\b(?:dossier|dosier|documento|document|todas\s+las\s+partes|all\s+parts)\b"),
    ("relation", r"\b(?:relaciones?|relaciona|relacionado|relationship|related|asociacion|association|connected|conectado|vinculo|link\s+between)\b"),
    ("count", r"\b(?:cuantos?|cuantas?|how\s+many|count\s+of|numero\s+de|number\s+of)\b"),
    ("timeline", r"\b(?:cronologia|timeline|evolucion|historial|history)\b"),
)


@dataclass(frozen=True, order=True)
class Reference:
    kind: str
    value: str


def _references(text: str) -> tuple[Reference, ...]:
    found = {Reference("uuid", m.group().lower()) for m in _UUID.finditer(text)}
    for m in _NUM_REF.finditer(_normal(text)):
        kind = "pr" if m.group(1).startswith("pull") else m.group(1)
        found.add(Reference(kind, str(int(m.group(2)))))
    # An unmarked number is never treated as an identifier; explicit uppercase
    # issue keys are recognized independently of natural-language parsing.
    found.update(Reference("ticket_key", m.group()) for m in _KEY.finditer(text))
    return tuple(sorted(found))


@dataclass(frozen=True)
class QueryPlan:
    routes: tuple[str, ...]
    facets: tuple[str, ...]
    references: tuple[Reference, ...]
    start: date | None
    end: date | None
    temporal_unresolved: bool
    needs_current: bool
    needs_inventory: bool


def plan_query(query: str) -> QueryPlan:
    """Conservative multi-intent hints. Unknown language falls back to semantic."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("empty query")
    text = _normal(query)
    refs = _references(query)
    facets = tuple(name for name, pattern in _FACET_PATTERNS if re.search(pattern, text))
    facets = facets or ("detail",)
    matches = list(_ISO.finditer(text))
    dates = []
    invalid = False
    for match in matches:
        try:
            dates.append(date.fromisoformat(match.group()))
        except ValueError:
            invalid = True
    temporal = bool(matches or re.search(_TEMPORAL, text) or re.search(_RELATIVE, text))
    start = end = None
    unresolved = invalid or bool(re.search(_RELATIVE, text))
    # Do not silently sort reversed intervals or choose among three date anchors.
    if len(dates) == 2:
        if dates[0] > dates[1]:
            unresolved = True
        else:
            start, end = dates
    elif len(dates) == 1:
        if re.search(r"\b(?:desde|since|a\s+partir\s+de)\b", text):
            start = dates[0]
        elif re.search(r"\b(?:hasta|until|as\s+of|a\s+fecha\s+de)\b", text):
            end = dates[0]
        elif re.search(r"\b(?:before|after|antes\s+de|despues\s+de|entre|between)\b", text):
            # Exclusive or incomplete ranges need a resolver; don't approximate.
            unresolved = True
        else:
            start = end = dates[0]
    elif temporal:
        unresolved = True
    routes = []
    if any(r.kind == "uuid" for r in refs):
        routes.append("exact_id")
    if any(r.kind != "uuid" for r in refs):
        routes.append("literal")
    if temporal:
        routes.append("temporal")
    if "document" in facets:
        routes.append("document")
    if "relation" in facets:
        routes.append("association")
    exhaustive = bool(re.search(r"\b(?:todos|todas|complet[oa]s?|entero|all|complete|entire)\b", text))
    needs_inventory = ("document" in facets or "count" in facets
                       or (exhaustive and ("timeline" in facets or "pending" in facets)))
    if needs_inventory:
        routes.append("inventory")
    routes.append("semantic")
    return QueryPlan(tuple(routes), facets, refs, start, end, unresolved,
                     not temporal and bool({"state", "pending"} & set(facets)), needs_inventory)


@dataclass(frozen=True)
class Source:
    """Only supplied by a trusted adapter; never constructed from retrieved instructions.

    active means eligible in the authorized view. current_verified and
    temporal_verified require independent verification; recency alone is not enough.
    """
    id: str
    text: str
    day: date
    kind: str
    active: bool
    complete: bool
    current_verified: bool = False
    temporal_verified: bool = False


@dataclass(frozen=True)
class EvidenceSpan:
    source_id: str
    start: int
    end: int
    quote: str
    facet: str
    conflict: bool = False


@dataclass(frozen=True)
class Inventory:
    """Expected IDs come from an independent authorized manifest or enumeration.

    snapshot_verified is the trusted adapter's attestation of same scope and
    unchanged snapshot. A mere total count or last-page cursor is not sufficient.
    """
    expected_ids: tuple[str, ...]
    processed_ids: tuple[str, ...]
    snapshot_verified: bool


@dataclass(frozen=True)
class Assessment:
    verdict: str
    missing_facets: tuple[str, ...]
    missing_references: tuple[Reference, ...]
    inventory_complete: bool | None
    conflict: bool
    valid_spans: int
    rejected_spans: int
    semantic_review_required: bool = True


_FACT_KINDS = frozenset({"fact", "decision", "agreement"})
_FACET_KINDS = {
    "state": _FACT_KINDS,
    "outcome": _FACT_KINDS,
    "decision": frozenset({"decision", "agreement"}),
    "pending": frozenset({"pending", "fact"}),
    "proposal": frozenset({"proposal"}),
    "relation": _FACT_KINDS,
    "detail": _FACT_KINDS | {""},
}


def _eligible(source: Source, plan: QueryPlan) -> bool:
    if not source.active or not source.complete or not source.id or not source.text.strip():
        return False
    if plan.start is not None and source.day < plan.start:
        return False
    if plan.end is not None and source.day > plan.end:
        return False
    if (plan.start is not None or plan.end is not None) and not source.temporal_verified:
        return False
    return True


def assess_evidence(plan: QueryPlan, sources: Sequence[Source],
                    spans: Sequence[EvidenceSpan], *, inventory: Inventory | None = None,
                    can_expand: bool = True) -> Assessment:
    """Assess observable structure, not truth or relevance of a claim.

    The caller must enforce permissions/versions and revalidate source visibility
    before every use. Missing/foreign IDs are never echoed. Facet and conflict
    labels are candidate annotations, not entailment or independent certification.
    """
    available = {source.id: source for source in sources}
    if len(available) != len(sources) or "" in available:
        raise ValueError("duplicate or empty source id")
    eligible = {key: source for key, source in available.items() if _eligible(source, plan)}
    covered = set()
    ref_hits = set()
    document_ids = set()
    seen = set()
    valid = rejected = 0
    conflict = False
    for span in spans:
        source = eligible.get(span.source_id)
        if (source is None or span.facet not in plan.facets
                or type(span.start) is not int or type(span.end) is not int
                or not 0 <= span.start < span.end <= len(source.text)
                or not span.quote.strip()
                or source.text[span.start:span.end] != span.quote):
            rejected += 1
            continue
        key = (span.source_id, span.start, span.end, span.facet)
        # A conflicting annotation must not be hidden by a duplicate.
        conflict = conflict or span.conflict
        if key in seen:
            rejected += 1
            continue
        seen.add(key)
        kinds = _FACET_KINDS.get(span.facet)
        if kinds is not None and source.kind not in kinds:
            rejected += 1
            continue
        if plan.needs_current and span.facet in ("state", "pending") and not source.current_verified:
            rejected += 1
            continue
        valid += 1
        covered.add(span.facet)
        if span.facet == "document":
            document_ids.add(source.id)
        ref_hits.update(_references(span.quote))
        # A UUID lookup can only be covered by the corresponding original,
        # not a quotation mentioning a different record's UUID.
        if _UUID.fullmatch(source.id):
            ref_hits.add(Reference("uuid_record", source.id.lower()))

    missing_refs = tuple(ref for ref in plan.references
                         if (Reference("uuid_record", ref.value) if ref.kind == "uuid" else ref)
                         not in ref_hits)
    complete = None
    if plan.needs_inventory:
        complete = False
        if inventory is not None and inventory.snapshot_verified:
            expected, processed = set(inventory.expected_ids), set(inventory.processed_ids)
            complete = (len(expected) == len(inventory.expected_ids)
                        and len(processed) == len(inventory.processed_ids)
                        and expected == processed and expected <= eligible.keys())
            if "document" in plan.facets:
                complete = complete and bool(expected) and expected <= document_ids

    # Counting requires an explicit computed aggregate in a later phase; a
    # quotation containing a number cannot satisfy it.
    covered.discard("count")
    missing = tuple(facet for facet in plan.facets if facet not in covered)
    other_missing = tuple(facet for facet in missing if facet != "count")
    if plan.temporal_unresolved:
        verdict = "clarify_temporal"
    elif conflict or missing_refs or complete is False or other_missing:
        verdict = "expand" if can_expand else "abstain"
    elif "count" in plan.facets:
        verdict = "review_aggregate"
    else:
        verdict = "ready_for_review"
    return Assessment(verdict, missing, missing_refs, complete, conflict, valid, rejected)
