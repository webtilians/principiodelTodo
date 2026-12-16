"""Public BOE metadata development comparison, no live ingestion.

Inputs are bounded extracts of publisher-rendered forward references and
sections, with original rules paraphrased. Compare automatically extracted
metadata edges with a manually checked ceiling and two hybrid controls.
"""
from dataclasses import dataclass
from datetime import date, datetime, time
from hashlib import sha256
import json
import re
from zoneinfo import ZoneInfo

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_public_revision_dev import MeteredStore
from observatory.mam_sqlite_dev1 import Candidate, Grant, retrieve
from observatory.mam_unified_contract import Claim, Original

ROOT = "https://www.boe.es/buscar/doc.php?id="
TZ = ZoneInfo("Europe/Madrid")
PREFIX = ("public-dev", "BOE")
OUTPUT_BYTES = 760
TARGET = re.compile(r"^CORRIGE errores de la Resolución de [0-9]{1,2} de diciembre de 2025 \(Ref\. (BOE-A-\d{4}-\d+)\)\.$", re.M)
CHANGE = re.compile(r"\bampl[ií]a(?:r)? el plazo de presentación de solicitudes hasta el día (?P<d>[0-9]{1,2}) de febrero de 2026\.", re.I)
UNCHANGED = re.compile(r"\bno supone una modificación del plazo establecido para la inscripción de solicitudes\b", re.I)
RULE = "20-días-hábiles-desde-el-día-siguiente-a-la-publicación"


@dataclass(frozen=True)
class Page:
    key: str
    published: date
    title: str
    section: str
    publisher_reference: str = ""

    @property
    def text(self):
        return "\n".join(filter(None, (self.title, self.section, self.publisher_reference)))


def page(number, day, title, section, reference=""):
    return Page("BOE-A-" + number, date.fromisoformat(day), title, section, reference)


PAGES = (
    page("2025-26629", "2025-12-26", "Convocatoria de Ayudantes de Investigación de Organismos Públicos",
         "Base 4.6. Se admiten solicitudes durante 20 días hábiles desde el día posterior a la publicación."),
    page("2025-27065", "2025-12-30", "Convocatoria de Técnicos Superiores Especializados de Organismos Públicos de Investigación",
         "Base 4.6. Se admiten solicitudes durante 20 días hábiles desde el día posterior a la publicación."),
    page("2025-27156", "2025-12-31", "Convocatoria de Profesorado de Investigación de Organismos Públicos",
         "Base 4.8. Se admiten solicitudes durante 20 días hábiles desde el día posterior a la publicación."),
    page("2026-1951", "2026-01-27", "Corrección de Ayudantes de Investigación de Organismos Públicos",
         "Ampliar el plazo de presentación de solicitudes hasta el día 10 de febrero de 2026.",
         "CORRIGE errores de la Resolución de 22 de diciembre de 2025 (Ref. BOE-A-2025-26629)."),
    page("2026-1953", "2026-01-27", "Corrección de Técnicos Superiores Especializados de Organismos Públicos de Investigación",
         "Ampliar el plazo de presentación de solicitudes hasta el día 12 de febrero de 2026.",
         "CORRIGE errores de la Resolución de 26 de diciembre de 2025 (Ref. BOE-A-2025-27065)."),
    page("2026-2102", "2026-01-29", "Corrección de Profesorado de Investigación de Organismos Públicos",
         "Se amplía el plazo de presentación de solicitudes hasta el día 13 de febrero de 2026.",
         "CORRIGE errores de la Resolución de 23 de diciembre de 2025 (Ref. BOE-A-2025-27156)."),
    page("2026-2936", "2026-02-09", "Corrección del temario de Técnicos Superiores Especializados de Organismos Públicos de Investigación",
         "Esta corrección no supone una modificación del plazo establecido para la inscripción de solicitudes.",
         "CORRIGE errores de la Resolución de 26 de diciembre de 2025 (Ref. BOE-A-2025-27065)."),
)
ORACLE = {"BOE-A-2026-1951": "BOE-A-2025-26629", "BOE-A-2026-1953": "BOE-A-2025-27065",
          "BOE-A-2026-2102": "BOE-A-2025-27156", "BOE-A-2026-2936": "BOE-A-2025-27065"}


def forward_target(line):
    matches = TARGET.findall(line)
    return matches[0] if len(matches) == 1 else None


def deadline_delta(section):
    if UNCHANGED.search(section):
        return None
    matches = tuple(CHANGE.finditer(section))
    if len(matches) != 1:
        return None
    try:
        return date(2026, 2, int(matches[0]["d"])).isoformat()
    except ValueError:
        return None


def evaluate(*, prefilter_publication=False, rank_entity_only=False):
    # Shared retrieval control: use the already-known entity label, not a document
    # ID, for the first search. Field verification is unchanged after retrieval.
    stores = {}
    pages = {p.key: p for p in PAGES}
    hashes = {p.key: sha256(p.text.encode()).digest() for p in PAGES}
    targets = {p.key: rid for p in PAGES if (rid := forward_target(p.publisher_reference))
               and rid in pages and pages[rid].published < p.published}
    edge_lists = {}
    manual_lists = {}
    for graph, links in ((edge_lists, targets), (manual_lists, ORACLE)):
        for child, parent in sorted(links.items(), key=lambda kv: (pages[kv[0]].published, kv[0]), reverse=True):
            graph.setdefault(parent, []).append(child)
    grant = {p.key: Grant((*PREFIX, targets.get(p.key, p.key)), True, True) for p in PAGES}

    def end(day):
        return datetime.combine(day, time.max, tzinfo=TZ)

    def claims(record, permission, scope):
        pid = record.id
        if pid not in pages or sha256(record.content.encode()).digest() != hashes[pid]:
            return None
        p = pages[pid]
        target = targets.get(pid)
        if p.publisher_reference:
            value = deadline_delta(p.section)
            if not target or not value:
                return None
        else:
            value = RULE
        excerpt = p.section
        offset = len(p.title) + 1
        received = end(p.published)  # day convention, not a publication hour
        return Candidate(Original(pid, scope, record.content, True, True),
                         Claim(pid, scope, "replace" if target else "assert", value, target,
                               received, received, offset, offset + len(excerpt), excerpt, True, True))

    def ranking_store(cutoff):
        key = cutoff.date() if prefilter_publication else None
        if key not in stores:
            db = stores[key] = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
            for p in PAGES:
                if key is not None and p.published > key:
                    continue
                db.add(MemoryRecord(id=p.key, content=p.text, kind=MemoryKind.EPISODIC,
                                    created_at=datetime(2026, 12, 16), importance=0.5,
                                    metadata={"source": ROOT + p.key}), alone=True)
        return stores[key]

    try:
        outcomes = []
        for original in PAGES[:3]:
            query = (original.title.removeprefix("Convocatoria de ") if rank_entity_only
                     else f"¿Qué plazo de solicitudes dice la {original.title} y qué cambió?")
            for day in ("2026-01-26", "2026-01-27", "2026-02-09"):
                cutoff = end(date.fromisoformat(day))
                db = ranking_store(cutoff)
                for k in (2, 3, 5):
                    head = [r.id for r in db.search(query, top_k=k, record_access=False)]
                    for arm in ("hybrid", "expanded-hybrid", "extracted", "manual"):
                        store = MeteredStore(db, "linked" if arm in {"extracted", "manual"} else arm,
                                             manual_lists if arm == "manual" else edge_lists)
                        hit = retrieve(store, query, (*PREFIX, original.key), grant, as_of=cutoff, known_at=cutoff,
                                       directed=arm != "hybrid", guarded_successors=True, candidate_limit=k,
                                       reverse_query_by_text=arm == "expanded-hybrid", extractor=claims)
                        ids = hit.resolution.evidence_ids
                        evidence = [{"id": rid, "text": pages[rid].section, "url": ROOT + rid} for rid in ids]
                        size = len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode())
                        assert len(ids) <= 2 and len(store.calls) <= 2 and size <= OUTPUT_BYTES
                        assert all(targets.get(rid, rid) == original.key and end(pages[rid].published) <= cutoff
                                   for rid in ids)
                        outcomes.append(dict(original=original.key, date=day, k=k, arm=arm,
                                             initials=head, publication_filtered=prefilter_publication,
                                             entity_only=rank_entity_only, status=hit.resolution.status,
                                             value=hit.resolution.value, evidence=evidence, calls=store.calls, bytes=size))
        return {"metadata_edges": targets, "outcomes": outcomes}
    finally:
        for db in stores.values():
            db.close()


if __name__ == "__main__":
    print(json.dumps({
        "postfilter": evaluate(),
        "prefilter": evaluate(prefilter_publication=True),
        "entity_first": evaluate(prefilter_publication=True, rank_entity_only=True),
    }, indent=2, ensure_ascii=False))
