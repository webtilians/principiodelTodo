"""Cross-domain questions, five candidate slots, fixed response byte cap.

Parts and their scopes are supplied in the fixture; no classifier or
natural-language splitter is being evaluated. No refills after dedup.
Same E5 model and same response packer in all arms. The explicit wide
control admits ten candidates in one call; it does not use equal compute.
"""
from collections import Counter
from datetime import datetime
from itertools import zip_longest
import json
from pathlib import Path
import sys

from observatory.ams_e5_local_dev import LocalE5
from observatory.ams_pg_paraphrase_ceiling_dev import ceiling
from observatory.ams_pg_revision_transfer_dev import PACKETS
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_flat_five_dev import FRONTS, flat_coverage
from observatory.ams_revision_read_pair_dev import BUDGETS
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

CASES = (
    (("Python", "Qué se aconseja en vez de utcnow", {"utc-new"}),
     ("Ubuntu", "Entorno del escritorio original de Noble", {"base"})),
    (("Python", "Cómo se abrían transacciones antes de autocommit", {"sql-old"}),
     ("PostgreSQL", "Si MERGE devuelve filas en PostgreSQL 15 y 17", {"merge15", "merge17"})),
    (("Ubuntu", "Qué motivó el retraso y cuándo salió el último Jammy", {"j5-delay", "j5-done"}),
     ("PostgreSQL", "Cuándo se integran los CTE en el motor", {"cte12"})),
    (("Python", "Si se puede respaldar SQLite mientras otras conexiones usan la base", {"backup"}),
     ("PostgreSQL", "De qué servidor debe proceder el manifiesto de copia previa", {"manifest"})),
    (("Ubuntu", "Qué provocó el aplazamiento del segundo mantenimiento de Noble", {"n2-delay"}),
     ("Python", "Qué hace Path.walk con enlaces si no los sigue", {"walk"})),
    (("PostgreSQL", "Qué mide la vista pg_stat_io", {"io"}),
     ("Ubuntu", "Qué kernel trae la última revisión Jammy", {"kernel"})),
    (("Python", "Cómo cambió la omisión de errores en Path.glob", {"glob-old", "glob-new"}),
     ("PostgreSQL", "Qué versión introduce copias incrementales", {"base17"}),
     ("Ubuntu", "Cómo se ofreció a Jammy el salto al primer mantenimiento de Noble", {"upgrade"})),
    (("Ubuntu", "Cuándo se publicó el primer mantenimiento de Noble", {"n1-done"}),
     ("Python", "Cómo indicar el huso al convertir una marca POSIX", {"timestamp"}),
     ("PostgreSQL", "Cómo saber qué operación generó cada fila de la fusión", {"action"})),
)


def slots(n):
    if n not in (2, 3):
        raise ValueError("fixture requires two or three supplied parts")
    return (3, 2) if n == 2 else (2, 2, 1)


def interleave(rows):
    return tuple(dict.fromkeys(r for batch in zip_longest(*rows) for r in batch if r is not None))


def evaluate(e5, *, wide=False):
    domains = {name.title(): rows for name, rows, _ in FRONTS}
    domains["PostgreSQL"] = PACKETS
    mixed = tuple(r for rows in domains.values() for r in rows)
    payload = {r.rid: r for r in mixed}
    e5.precompute("passage", (r.body for r in mixed))
    total = {}
    for seed in SEEDS:
        stores = {}
        try:
            e5.role = "passage"
            for scope, rows in {**domains, "all": mixed}.items():
                stores[scope] = db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=e5)
                for r in stream(seed, originals=rows):
                    db.add(MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime(2026, 12, 16), content=r.body,
                                        metadata={"source": r.source}), alone=True)
            e5.role = "query"
            def rank(scope, q, cap):
                return [r.id for r in stores[scope].search(q, top_k=cap, record_access=False)]
            for case in CASES:
                for parts in (case, tuple(reversed(case))):
                    full = "; ".join(f"{scope}: {q}" for scope, q, _ in parts)
                    expected = set().union(*(ids for _, _, ids in parts))
                    arms = {"global": (rank("all", full, 5), 1)}
                    if wide:
                        arms["global-wide"] = rank("all", full, 10), 1
                    for name, scoped in (("split-global", False), ("split-scoped", True)):
                        lists = [rank(scope if scoped else "all", f"{scope}: {q}", k)
                                 for (scope, q, _), k in zip(parts, slots(len(parts)), strict=True)]
                        assert sum(map(len, lists)) <= 5
                        arms[name] = interleave(lists), len(parts)
                    for cap in BUDGETS:
                        found_by_arm = {}
                        for name, (ranked, calls) in arms.items():
                            candidates = [payload[rid] for rid in ranked]
                            assert len(ranked) <= (10 if name == "global-wide" else 5)
                            ids, size, _ = flat_coverage(full, candidates, cap)
                            assert size <= cap
                            found = set(ids) & expected
                            found_by_arm[name] = found
                            total.setdefault((cap, name), Counter()).update(
                                cases=1, calls=calls, unique=len(ranked),
                                evidence=len(found), total=len(expected),
                                complete=expected <= found,
                                feasible=ceiling(mixed, expected, cap) == len(expected),
                                at_least_one_each=all(found & needed for _, _, needed in parts))
                        if wide:
                            w, s = found_by_arm["global-wide"], found_by_arm["split-global"]
                            total[cap, "global-wide"].update(
                                gained_vs_split=len(w - s), lost_vs_split=len(s - w),
                                case_gain_vs_split=len(w) > len(s),
                                case_loss_vs_split=len(w) < len(s))
        finally:
            for db in stores.values():
                db.close()
    return total


if __name__ == "__main__":
    print(json.dumps({f"{cap}-{arm}": row for (cap, arm), row in
                      evaluate(LocalE5(Path(sys.argv[1])), wide="--wide" in sys.argv[2:]).items()}, sort_keys=True))
