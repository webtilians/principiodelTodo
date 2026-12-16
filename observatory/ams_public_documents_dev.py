"""One external-origin case for AMS read-side evidence, not a population test.

Paraphrased public records, equal fixed candidate/UTF-8 budget per ranking.
This doesn't evaluate live rules, model answers, or discarding writes.
"""
from datetime import datetime
import json

from observatory.ams_equal_budget_dev import ARMS, BUDGETS, _pack
from observatory.ams_shadow_source_replay import Grant
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus

PROGRAM = "https://www.sercotelhoteles.com/es/openstay-lab"
MIRROR = "https://pro.frontpublic.sercotel.magnolia-platform.io/es/openstay-lab"
PDF = ("https://api.sercotelhoteles.com/dam/Acerca-de/OpenStayLab/Nuevas2/"
       "Bases-Legales-OpenStayLab-SEIDOR-SERCOTEL-2026-2027.pdf")
NEWS = ("https://es.linkedin.com/posts/sercotel-hotel-group_openstaylab-sercotel-seidor-"
        "activity-7537095754172108800-XYlm")
SCOPE = "public-official-excerpts"
CURRENT = "OpenStay Lab: las candidaturas de la segunda edición cierran el 18 de diciembre de 2026."

# The identical string is one rendered fact paraphrased the same way, not
# identity of the complete HTML pages. The mirror is never extra evidence.
ROWS = (
    ("official-page", CURRENT, PROGRAM + "#calendario", {"current"}, ("organizer", "calendar", "observed")),
    ("official-copy", CURRENT, MIRROR, {"current"}, ("organizer", "calendar", "observed")),
    ("old-bases", "Las bases iniciales de OpenStay Lab situaban el último día para presentar solicitudes el 11 de diciembre de 2026.",
     PDF + "#page=3", {"old"}, ("organizer", "pdf-deadline", "initial")),
    ("extension", "Sercotel anuncia que amplía el plazo para presentar candidaturas a la segunda edición de OpenStay Lab hasta el 18 de diciembre.",
     NEWS, {"current", "direction"}, ("organizer", "extension-post", "observed")),
    ("initial-terms", "Las bases de OpenStay Lab exigen que el equipo cuente con al menos dos personas operativas y que pueda trabajar en España.",
     PDF + "#page=4", {"terms"}, ("organizer", "pdf-conditions", "initial")),
)
QUERIES = (
    ("deadline", "¿Cuándo cierra la presentación de candidaturas de OpenStay Lab?", {"current"}),
    ("history", "¿Se amplió el plazo original de candidaturas de OpenStay Lab y a cuándo?", {"current", "old", "direction"}),
    ("requirements", "¿Cuántas personas tiene que tener el equipo y cuándo cierra la convocatoria de OpenStay Lab?", {"current", "terms"}),
)
LIMITS = (3, 5)


def evaluate():
    labels = {rid: gold for rid, _, _, gold, _ in ROWS}
    grants = {rid: Grant(SCOPE, verified_origin=origin) for rid, _, _, _, origin in ROWS}
    evidence = lambda ids: set().union(*(labels[rid] for rid in ids))
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        # Keep equal age/confidence/importance, so text match determines the ranking.
        for rid, raw, url, _, _ in ROWS:
            db.add(MemoryRecord(id=rid, content=raw, kind=MemoryKind.EPISODIC,
                                created_at=datetime(2026, 12, 16), importance=0.5,
                                metadata={"source": url}), alone=True)
        output = []
        for name, query, expected in QUERIES:
            for k in LIMITS:
                rank = db.search(query, top_k=k, record_access=False)
                pool = [(row, grants[row.id]) for row in rank if row.status == MemoryStatus.ACTIVE]
                ranked = [row.id for row, _ in pool]
                searched = evidence(ranked)
                for budget in BUDGETS:
                    for arm in ARMS:
                        ids, used = _pack(pool, arm, budget)
                        assert used <= budget and set(ids) <= set(ranked)
                        output.append(dict(query=name, k=k, budget=budget, arm=arm,
                                           ranked=ranked, ids=ids, bytes=used,
                                           kept=sorted(expected & evidence(ids)),
                                           absent_at_search=sorted(expected - searched),
                                           lost_at_packing=sorted((expected & searched) - evidence(ids)),
                                           complete=expected <= evidence(ids)))
        return output
    finally:
        db.close()


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))
