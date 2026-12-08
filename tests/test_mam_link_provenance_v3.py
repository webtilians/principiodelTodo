"""MAM-v1 DEV: verify citation provenance before candidate promotion.

The evidence index in this diagnostic contains manually labelled, structured
citations. Exact citation checks are not a semantic entailment verifier.
"""
from dataclasses import dataclass, replace
import json

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore, HashEmbeddingProvider
from infinito3.types import MemoryKind, MemoryRecord, MemoryStatus
from tests.test_mam_link_gate_v3 import CASES


@dataclass(frozen=True)
class Edge:
    scope: str
    anchor: str
    target: str
    relation: str


@dataclass(frozen=True)
class Citation:
    claim: Edge
    source: str
    start: int
    end: int
    excerpt: str


def supported(edge, citation, source, allowed, expected_scope):
    """Match an indexed assertion and recheck its authorized original span."""
    return bool(
        edge.scope == expected_scope
        and edge == citation.claim
        and citation.source in allowed
        and source is not None
        and source.id == citation.source
        and source.status is MemoryStatus.ACTIVE
        and 0 <= citation.start < citation.end <= len(source.content)
        and source.content[citation.start:citation.end] == citation.excerpt
        and citation.excerpt.strip()
    )


def compare():
    # Keep the existing cases and their expected evidence. The citations below
    # are an independently supplied fixture, not an output of the linker.
    rows = []
    for c in CASES:
        store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            docs = dict(c.records)
            for record_id, content in c.records:
                store.add(MemoryRecord(content, MemoryKind.EPISODIC, 0.5, id=record_id), alone=True)
            base = tuple(r.id for r in store.search(c.question, top_k=2, record_access=False))
            old = new = base
            if c.edge and base:
                anchor, target, relation, label = c.edge
                candidate = Edge(c.name, anchor, target, relation)
                evidence = None
                if c.name in {"new_date", "dependent_prep", "past_amount", "alternate_support"}:
                    evidence = Citation(Edge(c.name, "a", "b", c.intent),
                                        "b", 0, len(docs["b"]), docs["b"])
                if c.name == "plausible_bad_annotation":
                    # The link is backed by a real passage in this project, but
                    # the independently indexed claim belongs to an older shipment.
                    evidence = Citation(Edge(c.name, "previous_shipment", "x", "depends"),
                                        "x", 0, len(docs["x"]), docs["x"])
                if base[0] == anchor and relation == c.intent:
                    promoted = tuple(dict.fromkeys((anchor, target, *base)))[:2]
                    if label:
                        old = promoted
                    if evidence and supported(candidate, evidence, store.get(evidence.source),
                                              set(docs), c.name):
                        new = promoted
            rows.append((c.name, *(c.required <= set(ids) for ids in (base, old, new))))
        finally:
            store.close()
    return rows


def test_mam_provenance_rejects_mismatched_citations():
    claim = Edge("scope-a", "a", "b", "supersedes")
    source = MemoryRecord("Decision revision", MemoryKind.EPISODIC, 0.5, id="s")
    cite = Citation(claim, "s", 0, len(source.content), source.content)
    assert supported(claim, cite, source, {"s"}, "scope-a")
    assert not supported(claim, cite, source, set(), "scope-a")
    assert not supported(claim, cite, source, {"s"}, "scope-b")
    assert not supported(claim, cite, replace(source, status=MemoryStatus.FORGOTTEN), {"s"}, "scope-a")
    assert not supported(claim, cite, replace(source, content="Changed evidence"), {"s"}, "scope-a")
    assert not supported(claim, replace(cite, start=-1), source, {"s"}, "scope-a")
    assert not supported(claim, replace(cite, claim=replace(claim, anchor="old-a")),
                         source, {"s"}, "scope-a")


def test_mam_provenance_preserves_baseline_when_wrong_episode_is_cited():
    rows = {name: (base, labelled, verified) for name, base, labelled, verified in compare()}
    assert rows["plausible_bad_annotation"] == (True, False, True)
    assert rows["new_date"] == (False, True, True)


if __name__ == "__main__":
    test_mam_provenance_rejects_mismatched_citations()
    test_mam_provenance_preserves_baseline_when_wrong_episode_is_cited()
    rows = compare()
    print(json.dumps({"coverage": [sum(row[i] for row in rows) for i in (1, 2, 3)],
                      "cases": rows}))
