"""Frozen PostgreSQL transfer: account for ranking versus byte packing.
Gold-based ceilings diagnose losses; they are not deployable selectors.
Keep the same full records, byte budgets, and both existing flat selectors.
"""
from collections import Counter
from datetime import datetime
import json

from observatory.ams_pg_revision_transfer_dev import CASES, PACKETS
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_flat_five_dev import flat_coverage
from observatory.ams_revision_read_pair_dev import BUDGETS, choose, packet
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord

PARAPHRASES = (
    "¿Se podía obtener la fila modificada por la fusión en la edición quince, y en la diecisiete?",
    "¿En qué difieren la edición dieciséis y la siguiente al guardar solo cambios del clúster?",
    "¿Se inserta dentro de la consulta exterior una expresión común? Compárame la versión doce con la anterior.",
    "Compara si la sentencia de fusión devuelve filas, y cómo averiguar qué hizo con cada una.",
    "¿Se podía respaldar solo lo cambiado antes de la edición diecisiete y qué hay que activar en el registro?",
    "¿Cuándo puede integrarse una expresión común y dónde se inspeccionan lecturas y escrituras en la dieciséis?",
    "Compara qué devuelve la fusión y dime si el inventario de un respaldo puede pertenecer a otra máquina.",
    "En la carga inicial de una suscripción vieja, ¿se omiten las filas excluidas por el emisor?",
    "Para una fila de la fusión, ¿cómo distingo inserción, actualización y borrado?",
    "¿Qué vista de la dieciséis desglosa las operaciones de entrada y salida?",
)


def ceiling(rows, expected, cap):
    # All records have unit evidence weight; taking the cheapest gold records
    # maximizes cardinality exactly. Irrelevant records never help the oracle.
    cost = n = 0
    for size in sorted(len(packet(r)) for r in rows if r.rid in expected):
        if cost + size > cap:
            break
        cost += size
        n += 1
    return n


def evaluate():
    out = {}
    payload = {r.rid: r for r in PACKETS}
    for seed in SEEDS:
        db = ranking_store([MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime(2026, 12, 16), content=r.body,
                                        metadata={"source": r.source})
                            for r in stream(seed, originals=PACKETS)])
        try:
            for (kind, original, expected), paraphrase in zip(CASES, PARAPHRASES, strict=True):
                for form, q in (("original", original), ("paraphrase", paraphrase)):
                    ranked = [payload[r.id] for r in db.search(q, top_k=5, record_access=False)]
                    for cap in BUDGETS:
                        full = ceiling(PACKETS, expected, cap)
                        feasible = ceiling(ranked, expected, cap)
                        for arm, ids in (("hybrid", choose(q, ranked, {}, cap, "hybrid")[0]),
                                         ("cover", flat_coverage(q, ranked, cap)[0])):
                            found = len(set(ids) & expected)
                            assert found <= feasible <= full <= len(expected)
                            out.setdefault((form, cap, arm, kind), Counter()).update(
                                total=len(expected), budget_gap=len(expected)-full,
                                rank_gap=full-feasible, pack_gap=feasible-found,
                                evidence=found, complete=found == len(expected), count=1)
        finally:
            db.close()
    return out


if __name__ == "__main__":
    totals = {}
    for (form, cap, arm, _), v in evaluate().items():
        totals.setdefault(f"{form}-{cap}-{arm}", Counter()).update(v)
    print(json.dumps(totals, sort_keys=True))
