"""Third AMS source. Freeze questions, eight orders and 355/525 byte caps.

Compare exact same serialized records for hybrid 4/5, lexical cover at 5,
resident pairing at 4, and resident plus up to one linked read. Prefer
transfer only if no stratum regresses versus strongest flat at both caps.
Evidence IDs, not generated answers. Spanish paraphrases of official docs;
relations and gold IDs supplied by experiment author, not extracted.
"""
from collections import Counter
from datetime import datetime
import json

from observatory.ams_revision_pair_budget_dev import Revision, SEEDS, stream
from observatory.ams_revision_flat_five_dev import flat_coverage
from observatory.ams_revision_read_pair_dev import BUDGETS, choose, packet
from observatory.ams_revision_redundant_read_dev import choose_resident
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord

PG = "https://www.postgresql.org/docs/"
ROWS = (
    ("merge15", "merge-return", "15/sql-merge.html", "PostgreSQL 15: MERGE no admite la cláusula RETURNING."),
    ("merge17", "merge-return", "17/sql-merge.html", "PostgreSQL 17: MERGE admite RETURNING para devolver datos de las filas que modifica."),
    ("base16", "base-incr", "16/app-pgbasebackup.html", "En PostgreSQL 16, pg_basebackup toma una copia base del clúster en ejecución; no ofrece modo incremental."),
    ("base17", "base-incr", "17/app-pgbasebackup.html", "pg_basebackup admite copias incrementales desde la versión 17 del servidor."),
    ("cte11", "inline", "12/release-12.html", "Antes de PostgreSQL 12, los CTE se evaluaban aparte y no se integraban en la consulta exterior."),
    ("cte12", "inline", "12/release-12.html", "Desde PostgreSQL 12 se integra un CTE no recursivo, con una sola referencia y sin efectos secundarios; MATERIALIZED lo evita."),
    ("wal", "", "17/runtime-config-wal.html", "Las copias incrementales requieren activar la generación de resúmenes WAL con summarize_wal."),
    ("action", "", "17/release-17.html", "merge_action() identifica qué operación generó cada fila devuelta."),
    ("io", "", "16/release-16.html", "PostgreSQL 16 incorpora la vista pg_stat_io para estudiar la actividad de entrada y salida."),
    ("rows", "", "15/logical-replication-row-filter.html", "Si el suscriptor es anterior a 15, durante la copia inicial no aplica los filtros de filas de la publicación."),
    ("manifest", "", "17/continuous-archiving.html", "Para la copia incremental hay que aportar el manifiesto de una copia previa del mismo servidor."),
)
CASES = (
    ("revision", "Qué cambió en MERGE RETURNING entre las versiones 15 y 17", {"merge15", "merge17"}),
    ("revision", "Qué cambió en pg_basebackup entre 16 y 17 para respaldos incrementales", {"base16", "base17"}),
    ("revision", "Cómo se evaluaban los CTE antes de 12 y qué cambió en 12", {"cte11", "cte12"}),
    ("mixed", "Qué cambió en MERGE respecto a RETURNING y cómo sé qué operación generó una fila", {"merge15", "merge17", "action"}),
    ("mixed", "Antes de 17 podía hacer pg_basebackup incremental y qué ajuste de WAL necesita ahora", {"base16", "base17", "wal"}),
    ("mixed", "Qué cambió desde 12 en CTE y qué vista mide actividad de entrada y salida en 16", {"cte11", "cte12", "io"}),
    ("mixed", "Qué cambió en MERGE RETURNING y de qué servidor debe proceder un manifiesto de respaldo", {"merge15", "merge17", "manifest"}),
    ("single", "Se aplican filtros de filas en la copia inicial si el suscriptor es anterior a 15", {"rows"}),
    ("single", "Cómo identifico qué operación produjo una fila devuelta por MERGE", {"action"}),
    ("single", "Qué es pg_stat_io para PostgreSQL 16", {"io"}),
)
PACKETS = tuple(Revision(rid, rid, PG + source, body, group) for rid, group, source, body in ROWS)


def evaluate():
    out = {}
    groups = {r.group: tuple(p for p in PACKETS if r.group == p.group)
              for r in PACKETS if r.group}
    index = {g: tuple(r.rid for r in rows) for g, rows in groups.items()}
    payload = {r.rid: r for r in PACKETS}
    for seed in SEEDS:
        db = ranking_store([MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime(2026, 12, 16), content=r.body,
                                        metadata={"source": r.source})
                            for r in stream(seed, originals=PACKETS)])
        try:
            for kind, q, expected in CASES:
                rank = {k: [payload[r.id] for r in db.search(q, top_k=k, record_access=False)]
                        for k in (4, 5)}
                for cap in BUDGETS:
                    arms = {
                        "hybrid4": choose(q, rank[4], {}, cap, "hybrid"),
                        "hybrid5": choose(q, rank[5], {}, cap, "hybrid"),
                        "cover5": flat_coverage(q, rank[5], cap),
                        "resident": choose_resident(q, rank[4], lambda _: (), index, cap)[:2] + (0,),
                        "fetch": choose_resident(q, rank[4], lambda g: groups.get(g, ()), index, cap)[:3],
                    }
                    feasible = sum(len(packet(payload[rid])) for rid in expected) <= cap
                    for arm, (ids, size, reads) in arms.items():
                        assert size <= cap
                        found = set(ids)
                        out.setdefault((cap, arm, kind), Counter()).update(
                            evidence=len(found & expected), total=len(expected),
                            complete=expected <= found, feasible=feasible,
                            queries=1, reads=reads)
        finally:
            db.close()
    return out


if __name__ == "__main__":
    print(json.dumps({"-".join(map(str, k)): v for k, v in evaluate().items()}, sort_keys=True))
