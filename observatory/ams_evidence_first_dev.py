"""Public cross-domain repeat-packing check, no ingest filtering or deletion."""
from datetime import datetime
import json

from observatory.ams_equal_budget_dev import BUDGETS, _pack
from observatory.ams_public_documents_dev import ROWS, QUERIES
from observatory.ams_shadow_source_replay import Grant
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

ADESP = "https://calendario.adesp.es/"
BOE = "https://www.boe.es/buscar/doc.php?id="


def row(key, text, url, tag, origin):
    return key, text, url, {tag}, origin


SPORT_DATE = "DH Molinos O Páramo: Campeonato de España de descenso, provisional el 9 de mayo de 2027."
SPORT = (
    row("adesp-c27-0875", SPORT_DATE,
        ADESP + "competicion/campeonato-de-espana-btt-dhi-dh-molinos-o-paramo-c27-0875/", "current",
        ("adesp", "c27-0875-date", "captured")),
    row("adesp-agenda-entry", SPORT_DATE, ADESP + "agenda/", "current",
        ("adesp", "c27-0875-date", "captured")),
    row("June-article", "La noticia de junio sitúa el Nacional de descenso DH Molinos O Páramo en el 30 de mayo de 2027.",
        "https://esmtb.com/el-campeonato-de-espana-de-xcm-y-las-copas-de-espana-de-xco-xcm-gravel-y-dh-2027-ya-tienen-fechas-y-sedes/",
        "old", ("esmtb", "june-calendar-date", "published")),
    row("club-cup", "La Copa de España de descenso 2026 DH Molinos O Páramo admite Máster 40 el 26 de abril de 2026.",
        "https://www.dhgteam.es/dh-molinos-copa-de-espana-2026/", "cup26", ("club", "cup26", "published")),
    row("adesp-xco", "La Copa de España BTT XCO Penas de Rodas figura el 8 y 9 de mayo de 2027 en Outeiro de Rei.",
        ADESP + "competicion/copa-de-espana-btt-xco-g-p-internacional-xco-penas-de-rodas-c27-0872/",
        "xco", ("adesp", "c27-0872-date", "captured")),
)
TECH = "Técnicos Superiores Especializados de Organismos Públicos: plazo de 20 días hábiles desde el día siguiente a la publicación."
PUBLISHER = (
    row("boe-27065", TECH, BOE + "BOE-A-2025-27065", "old", ("boe", "27065-b4.6", "published")),
    row("boe-27065-pdf", TECH, "https://www.boe.es/boe/dias/2025/12/30/pdfs/BOE-A-2025-27065.pdf",
        "old", ("boe", "27065-b4.6", "published")),
    row("boe-1953", "Técnicos Superiores Especializados de Organismos Públicos: la corrección amplía solicitudes hasta el 12 de febrero de 2026.",
        BOE + "BOE-A-2026-1953", "current", ("boe", "1953-plazo", "published")),
    row("boe-2936", "Técnicos Superiores Especializados de Organismos Públicos: se corrige el temario, sin modificar el plazo de inscripción.",
        BOE + "BOE-A-2026-2936", "syllabus", ("boe", "2936-temario", "published")),
    row("boe-1951", "Ayudantes de Investigación de Organismos Públicos: la corrección amplía solicitudes hasta el 10 de febrero de 2026.",
        BOE + "BOE-A-2026-1951", "other", ("boe", "1951-plazo", "published")),
)
CASES = (
    ("openstay", ROWS, QUERIES),
    ("sport", SPORT, (
        ("sport-date", "¿Qué fechas se publicaron para DH Molinos O Páramo Campeonato de España de descenso 2027?", {"current", "old"}),
        ("cup-category", "¿La Copa de España DH Molinos en 2026 admitía Máster 40?", {"cup26"}),
    )),
    ("boe", PUBLISHER, (
        ("boe-date", "¿Qué plazo original y qué ampliación se publicaron para Técnicos Superiores Especializados?", {"old", "current"}),
        ("boe-syllabus", "¿La corrección del temario de Técnicos Superiores Especializados cambió el plazo ampliado?", {"current", "syllabus"}),
    )),
)
ARMS = ("hybrid", "hybrid_verified", "hybrid_group_ids", "new_sources_first")


def defer_verified_replays(pool):
    """Stable order of independent receipts; no proof is thrown out.

    Identical content is insufficient: only identical trusted scope, versioned
    origin and content may be deferred. Unverified origins stay in rank order.
    """
    seen, main, deferred = set(), [], []
    for item in pool:
        doc, grant = item
        origin = grant.verified_origin
        key = (grant.scope, origin, doc.content) if origin and all(origin) else None
        if key is not None and key in seen:
            deferred.append(item)
        else:
            main.append(item)
            if key is not None:
                seen.add(key)
    return main + deferred


def evaluate():
    out = []
    for domain, records, queries in CASES:
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            labels = {key: tags for key, _, _, tags, _ in records}
            grants = {key: Grant(domain, verified_origin=origin) for key, _, _, _, origin in records}
            for key, body, url, _, _ in records:
                db.add(MemoryRecord(id=key, content=body, kind=MemoryKind.EPISODIC,
                                    created_at=datetime(2026, 12, 16), importance=0.5,
                                    metadata={"source": url}), alone=True)
            for name, query, required in queries:
                for k in (3, 5):
                    rank = db.search(query, top_k=k, record_access=False)
                    pool = [(r, grants[r.id]) for r in rank]
                    ranking = [r.id for r in rank]
                    present = set().union(*(labels[rid] for rid in ranking))
                    for budget in BUDGETS:
                        for arm in ARMS:
                            if arm == "new_sources_first":
                                ids, used = _pack(defer_verified_replays(pool), "hybrid_group_ids", budget)
                            else:
                                ids, used = _pack(pool, arm, budget)
                            found = set().union(*(labels[rid] for rid in ids))
                            assert set(ids) <= set(ranking) and 0 <= used <= budget
                            out.append(dict(domain=domain, query=name, k=k, budget=budget, arm=arm,
                                            ranking=ranking, ids=ids, bytes=used,
                                            kept=sorted(found & required), absent=sorted(required - present),
                                            packing_loss=sorted((required & present) - found),
                                            off_topic=sum(not (labels[rid] & required) for rid in ids),
                                            complete=required <= found))
        finally:
            db.close()
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
