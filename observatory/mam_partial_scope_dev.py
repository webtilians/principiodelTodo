"""Partial identity control using public race excerpts and fixed query grammar."""
from collections import defaultdict
from datetime import datetime
import json
import re

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_race_identity_dev import CAP, DOCS, evidence_key, fold

QUERIES = (
    ("short-date", "¿Qué día es DH Molinos?"),
    ("short-master", "¿Máster 40 en DH Molinos?"),
    ("alternate-place", "¿Cuándo fue el descenso en O Páramo?"),
    ("national-27", "¿Máster 40 en el Nacional DH Molinos 2027?"),
    ("cup-26", "¿Máster 40 en la Copa de España de DH Molinos 2026?"),
    ("no-year", "¿Qué día es el Nacional DH Molinos?"),
    ("wrong-series", "¿El Campeonato de España DH Molinos 2026 admite Máster 40?"),
    ("no-location", "¿Hay Máster 40 en el Nacional de descenso 2027?"),
)


def clues(question):
    words = fold(question)
    tokens = set(words.split())
    years = {int(y) for y in re.findall(r"\b20[0-9]{2}\b", words)}
    # Fixed alias and vocabulary for this small local control, shared by arms.
    venue = "paramo" if tokens & {"paramo", "molinos"} else None
    discipline = "descenso" if tokens & {"descenso", "dh", "dhi", "downhill", "molinos"} else None
    series = set()
    if "campeonato de espana" in words or "nacional" in tokens:
        series.add("campeonato de espana")
    if "copa de espana" in words or "copa" in tokens:
        series.add("copa de espana")
    return venue, discipline, years, series


def eligible(d, hints):
    venue, discipline, years, series = hints
    v, category, year, level = d.signature
    return (venue is not None and v == venue and (discipline is None or discipline == category)
            and (not years or year in years) and (not series or level in series))


def decision(hints, candidates):
    signatures = {d.signature for d in candidates}
    if not hints[0]:
        return "needs-location"
    if not signatures:
        return "no-scoped-evidence"
    if len(signatures) > 1:
        return "clarify-with-options"
    if len(hints[2]) != 1:
        # A single search hit does not establish that there is only one edition.
        return "needs-year"
    return "scoped-in-fixture"


def pack(docs, status):
    selected, seen = [], set()
    for d in docs:
        key = d.signature if status == "clarify-with-options" else evidence_key(d)
        if key in seen:
            continue
        selected.append(d)
        seen.add(key)
        if len(selected) == 2:
            break
    return selected


def evaluate():
    full = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    scopes = defaultdict(list)
    lookup = {d.key: d for d in DOCS}
    try:
        for d in DOCS:
            scopes[d.signature[:2]].append(d.key)
            full.add(MemoryRecord(id=d.key, content=d.text, kind=MemoryKind.EPISODIC,
                                  created_at=datetime(2026, 12, 16), importance=0.5), alone=True)
        results = []
        for label, query in QUERIES:
            hints = clues(query)
            for k in (2, 3, 5):
                initial = [r.id for r in full.search(query, top_k=k, record_access=False)]
                anchor = next((lookup[rid] for rid in initial if eligible(lookup[rid], hints)), None)
                for arm in ("hybrid-expanded", "facet-relations", "metadata-filtered-diverse"):
                    calls, second = 1, []
                    if anchor:
                        calls += 1
                        if arm == "hybrid-expanded":
                            v, d, _, _ = anchor.signature
                            widened = f"{query} {v} {d} calendario ediciones inscripción"
                            second = [r.id for r in full.search(widened, top_k=k, record_access=False)]
                        else:
                            # One bounded, distinct-edition lookup. The comparison
                            # control obtains the same candidates by applying a
                            # declarative filter over the tiny metadata snapshot.
                            keys = (scopes[anchor.signature[:2]]
                                    if arm == "facet-relations" else
                                    [d.key for d in DOCS if d.signature[:2] == anchor.signature[:2]])
                            matching = [lookup[key] for key in keys if eligible(lookup[key], hints)]
                            known = {lookup[key].signature for key in initial if eligible(lookup[key], hints)}
                            matching.sort(key=lambda d: (d.signature in known, d.date_type != "provisional", d.key))
                            second = [d.key for d in pack(matching, "clarify-with-options")[:k]]
                    gathered = [lookup[key] for key in dict.fromkeys(initial + second)
                                if eligible(lookup[key], hints)]
                    status = decision(hints, gathered)
                    chosen = pack(gathered, status) if status in {"scoped-in-fixture", "clarify-with-options"} else []
                    evidence = [{"id": d.key, "url": d.url, "text": d.excerpt} for d in chosen]
                    size = len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode())
                    assert len(second) <= k and calls <= 2 and size <= CAP
                    answers = {"master40": "verified-present" if any(d.master40 is True for d in chosen) else "unverified"} if status == "scoped-in-fixture" else {}
                    results.append(dict(query=label, arm=arm, k=k, initial=initial, second=second,
                                        calls=calls, status=status, evidence=evidence, bytes=size,
                                        alternatives=sorted({d.signature for d in chosen}) if status == "clarify-with-options" else [],
                                        answers=answers))
        return results
    finally:
        full.close()


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
