"""Conservative routing probe, not a general intent parser."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys

from observatory.ams_e5_cross_scope_dev import interleave, slots
from observatory.ams_e5_local_dev import LocalE5
from observatory.ams_pg_revision_transfer_dev import PACKETS
from observatory.ams_revision_flat_five_dev import FRONTS, flat_coverage
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

CASES = (
    (("¿Qué se aconseja en Python en lugar de utcnow?", "¿Qué escritorio trae Ubuntu Noble?"), " ", {"utc-new","base"}),
    (("¿A partir de qué versión PostgreSQL ofrece respaldo incremental?", "¿Cuál fue el motivo del retraso de Ubuntu 22.04.5?"), "; ", {"base17","j5-delay"}),
    (("¿Qué contabiliza pg_stat_io en PostgreSQL?", "¿Cómo se pasa zona horaria al interpretar un timestamp POSIX en Python?"), " ", {"io","timestamp"}),
    (("Dime qué hace Path.walk con enlaces sin seguirlos", "y qué núcleo trae Ubuntu 22.04.5"), " ", {"walk","kernel"}),
    (("En PostgreSQL 15 y 17 compara si MERGE devuelve filas; me interesan ambas versiones.",), "", {"merge15","merge17"}),
    (("Para Ubuntu Noble: ¿qué escritorio trae? No preguntaba por el kernel.",), "", {"base"}),
    (("En Python describe el tratamiento de los errores de lectura de Path.glob; compara antes y después.",), "", {"glob-old","glob-new"}),
    (("¿Qué fecha de salida tuvo Ubuntu 22.04.5 y por qué se retrasó?",), "", {"j5-delay","j5-done"}),
    (("¿Cuál era la forma antigua de abrir transacciones SQLite en Python?", "¿De qué servidor debe proceder el manifiesto de PostgreSQL?", "¿Qué núcleo trae Ubuntu 22.04.5?"), " ", {"sql-old","manifest","kernel"}),
    (("En el backup SQLite; ¿pueden seguir trabajando las otras conexiones?",), "", {"backup"}),
    (("¿Qué evento retrasa el segundo mantenimiento de Ubuntu Noble?", "¿Cuándo se integran los CTE en PostgreSQL?"), " Y también dime: ", {"n2-delay","cte12"}),
    (("¿Cuándo se publicó el primer mantenimiento de Noble? ¿Y cuándo se ofreció el salto a Jammy?",), "", {"n1-done","upgrade"}),
)


def parse(text, arm):
    if arm == "naive":
        parts = tuple(p.strip() for p in re.split(r";|(?<=\?)\s+(?=¿)", text) if p.strip())
        return parts if 2 <= len(parts) <= 3 else (text,)
    if arm == "guard" and re.fullmatch(r"¿[^¿?]+\?(?:\s*;?\s*¿[^¿?]+\?){1,2}", text):
        return tuple(re.findall(r"¿[^¿?]+\?", text))
    return (text,)


def evaluate(e5):
    rows = (*PACKETS, *(r for _, corpus, _ in FRONTS for r in corpus))
    payload = {r.rid: r for r in rows}
    totals = {}
    parser = {arm: Counter() for arm in ("naive", "guard")}
    for gold, join, _ in CASES:
        for arm in parser:
            actual = parse(join.join(gold), arm)
            parser[arm].update(exact=actual == gold, false_split=len(gold)==1 and len(actual)>1,
                               missed=len(gold)>1 and len(actual)==1)
    e5.precompute("passage", (r.body for r in rows))
    for seed in SEEDS:
        e5.role = "passage"
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=e5)
        try:
            for r in stream(seed, originals=rows):
                db.add(MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                    created_at=datetime(2026, 12, 16), content=r.body,
                                    metadata={"source":r.source}), alone=True)
            e5.role = "query"
            def rank(q, n):
                return [r.id for r in db.search(q, top_k=n, record_access=False)]
            for gold, join, expected in CASES:
                full = join.join(gold)
                for cap in (355, 525):
                    baseline = set()
                    for arm in ("unsplit","naive","guard","gold"):
                        parts = gold if arm == "gold" else parse(full, arm)
                        ranked = rank(parts[0],5) if len(parts)==1 else interleave(
                            [rank(q,n) for q,n in zip(parts,slots(len(parts)),strict=True)])
                        ids, size, _ = flat_coverage(full, [payload[r] for r in ranked], cap)
                        assert len(ranked)<=5 and size<=cap
                        found = set(ids)&expected
                        if arm=="unsplit":
                            baseline=found
                        group = "single" if len(gold)==1 else "mixed"
                        totals.setdefault(f"{cap}-{group}-{arm}",Counter()).update(
                            evidence=len(found), expected=len(expected), complete=found==expected,
                            lost=len(baseline-found), gained=len(found-baseline), calls=len(parts), cases=1)
        finally:
            db.close()
    return {"parsers":parser,"quality":totals}


if __name__ == "__main__":
    print(json.dumps(evaluate(LocalE5(Path(sys.argv[1]))),sort_keys=True, indent=2))
