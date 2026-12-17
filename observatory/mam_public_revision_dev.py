"""Public-source development trace for a field-specific MAM revision.

Fixture binds short paraphrases to organizer links and manually verified claims.
Snapshot receipt times are experimental cuts, not exact publication timestamps.
No runtime edits, automatic relationship inference, or application advice.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_sqlite_dev1 import Candidate, Grant, retrieve
from observatory.mam_unified_contract import Claim, Original

INITIAL = datetime(2026, 11, 17, tzinfo=timezone.utc)
LATER = datetime(2026, 12, 16, tzinfo=timezone.utc)
PDF = ("https://api.sercotelhoteles.com/dam/Acerca-de/OpenStayLab/Nuevas2/"
       "Bases-Legales-OpenStayLab-SEIDOR-SERCOTEL-2026-2027.pdf#page=3")
SITE = "https://www.sercotelhoteles.com/es/openstay-lab#calendario"
NEWS = ("https://es.linkedin.com/posts/sercotel-hotel-group_openstaylab-sercotel-seidor-"
        "activity-7537095754172108800-XYlm")
SCOPE = ("public-dev", "openstay-2")
EVIDENCE_BYTES = 520


@dataclass(frozen=True)
class Evidence:
    key: str
    text: str
    url: str
    field: str
    value: str
    received: datetime
    target: str | None = None


EVIDENCE = (
    Evidence("deadline-initial", "Las bases iniciales de OpenStay Lab cierran el plazo de candidaturas el 11 de diciembre de 2026.",
             PDF, "deadline", "2026-12-11", INITIAL),
    Evidence("extension", "Sercotel anuncia una prórroga hasta el 18 de diciembre para la segunda edición.",
             NEWS, "deadline", "2026-12-18", LATER, "deadline-initial"),
    Evidence("winners-pdf", "Las bases de OpenStay Lab prevén comunicar quién ganó el 18 de junio de 2027.",
             PDF, "winners", "2027-06-18", INITIAL),
    Evidence("winners-web", "El calendario de OpenStay Lab fija el anuncio de las startups ganadoras el 7 de junio de 2027.",
             SITE, "winners", "2027-06-07", LATER),
    Evidence("evaluation", "OpenStay Lab evalúa y preselecciona candidaturas hasta el 15 de enero de 2027.",
             SITE, "selection", "2027-01-15", LATER),
    Evidence("demo-day", "OpenStay Lab dedica el 24 de mayo de 2027 a presentar los resultados de los pilotos.",
             SITE, "demo", "2027-05-24", LATER),
)


def _digest(raw):
    return sha256(raw.encode("utf-8")).hexdigest()


class MeteredStore:
    def __init__(self, store, arm, edges):
        self.store, self.arm, self.edges, self.calls = store, arm, edges, []

    def get(self, key):
        return self.store.get(key)

    def search(self, query, *, top_k, record_access):
        follow = bool(self.calls) and self.arm == "linked"
        self.calls.append(("edge" if follow else "hybrid", top_k))
        if follow:
            return [r for key in self.edges.get(query, ())[:top_k] if (r := self.get(key))]
        if len(self.calls) > 1:
            query += " cambio modificación amplía prórroga última versión vigente"
        return self.store.search(query, top_k=top_k, record_access=record_access)


def evaluate():
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    known = {ev.key: (ev, _digest(ev.text)) for ev in EVIDENCE}
    grants = {ev.key: Grant((*SCOPE, ev.field), True, True) for ev in EVIDENCE}
    # The announcement provides explicit direction for this field alone.
    edges = {"deadline-initial": ("extension",)}

    def extract(record, grant, scope):
        if record.id not in known:
            return None
        e, fingerprint = known[record.id]
        if _digest(record.content) != fingerprint or grant.scope != (*SCOPE, e.field) or grant.scope != scope:
            return None
        orig = Original(e.key, scope, record.content, True, True)
        claim = Claim(e.key, scope, "replace" if e.target else "assert", e.value, e.target,
                      e.received, e.received, 0, len(record.content), record.content, True, True)
        return Candidate(orig, claim)

    try:
        # Fixed equal lexical ranking weights. Do not copy fixture cutoffs into ranking age.
        for ev in EVIDENCE:
            db.add(MemoryRecord(id=ev.key, content=ev.text, kind=MemoryKind.EPISODIC,
                                created_at=LATER.replace(tzinfo=None), importance=0.5, metadata={"source": ev.url}),
                   alone=True)
        result = []
        queries = [
            ("deadline", "¿Qué plazo de candidaturas fijaban las bases iniciales de OpenStay Lab y cuál quedó?"),
            ("winners", "¿Cuándo anuncian las startups ganadoras de OpenStay Lab?"),
        ]
        for field, query in queries:
            for run, as_of, known_at in (("current", LATER, LATER), ("before", INITIAL, INITIAL),
                                         ("not-yet-known", LATER, INITIAL)):
                for k in (2, 3, 5, 6):
                    head = [r.id for r in db.search(query, top_k=k, record_access=False)]
                    for arm in ("hybrid", "expanded-hybrid", "linked"):
                        store = MeteredStore(db, arm, edges)
                        hit = retrieve(store, query, (*SCOPE, field), grants, as_of=as_of, known_at=known_at,
                                       directed=arm != "hybrid", guarded_successors=True, candidate_limit=k,
                                       reverse_query_by_text=arm == "expanded-hybrid", extractor=extract)
                        ids = hit.resolution.evidence_ids
                        assert len(ids) <= 2 and len(store.calls) <= 2
                        assert all(key in known and known[key][0].field == field and
                                   known[key][0].received <= known_at for key in ids)
                        public = [{"id": key, "text": known[key][0].text, "url": known[key][0].url} for key in ids]
                        size = len(json.dumps(public, ensure_ascii=False, separators=(",", ":")).encode())
                        assert size <= EVIDENCE_BYTES
                        result.append(dict(field=field, time=run, k=k, arm=arm, head=head,
                                           status=hit.resolution.status, value=hit.resolution.value,
                                           evidence=public, bytes=size, calls=store.calls))
        return result
    finally:
        db.close()


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))
