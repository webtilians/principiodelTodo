"""Fourth source, official Rust Edition Guide; fixed offline retrieval transfer."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

from observatory.ams_e5_local_dev import LocalE5
from observatory.ams_pg_paraphrase_ceiling_dev import ceiling
from observatory.ams_revision_pair_budget_dev import Revision, SEEDS, stream
from observatory.ams_revision_flat_five_dev import flat_coverage
from observatory.ams_revision_read_pair_dev import packet
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

BASE = "https://doc.rust-lang.org/edition-guide/rust-2024/"
DATA = (
    ("if-old", "temporary-if-let-scope", "Antes de Rust 2024, el temporal de la expresión examinada por if let podía seguir vivo durante la rama else."),
    ("if-new", "temporary-if-let-scope", "En Rust 2024, if let libera los temporales de la expresión examinada antes de entrar al else."),
    ("tail-new", "temporary-tail-expr-scope", "Rust 2024 puede liberar los temporales de la expresión final del bloque antes que las variables locales."),
    ("tail-lint", "temporary-tail-expr-scope", "El aviso tail_expr_drop_order detecta temporales de la expresión final con destructor Drop no trivial."),
    ("gen-new", "gen-keyword", "Rust 2024 reserva gen para posibles bloques futuros destinados a facilitar iteradores."),
    ("gen-fix", "gen-keyword", "Un identificador llamado gen puede pasar a r#gen; cargo fix --edition activa el aviso keyword_idents_2024 que aplica el cambio."),
    ("extern-new", "unsafe-extern", "En edición Rust 2024, extern debe estar marcado unsafe; la sintaxis estaba disponible en todas las ediciones desde Rust 1.82."),
    ("extern-items", "unsafe-extern", "Dentro de unsafe extern pueden especificarse elementos como safe o unsafe; si no se marca un elemento, es unsafe."),
    ("static-lint", "static-mut-references", "En Rust 2024, static_mut_refs pasa a nivel deny por defecto, tanto para referencias compartidas como mutables."),
    ("static-hidden", "static-mut-references", "Al formatear una variable static mut o llamar a un método, es posible crear una referencia implícita sin escribir &."),
    ("match-mut", "match-ergonomics", "En Rust 2024, mut, ref y ref mut en el binding exigen prefijo de patrón explícito, sin saltarse referencias anteriores."),
    ("match-ref", "match-ergonomics", "En Rust 2024, los patrones & y &mut solo se permiten en el prefijo totalmente explícito, con modo por defecto move."),
)
ROWS = tuple(Revision(rid, rid, BASE+topic+".html", body, topic) for rid,topic,body in DATA)
CASES = (
    ("simple", "¿En qué momento se destruye lo temporal del if condicional al ir por la alternativa?", {"if-new"}),
    ("simple", "¿Qué novedad prepara el nombre reservado para construir secuencias?", {"gen-new"}),
    ("simple", "Al declarar funciones de otro lenguaje, ¿qué se exige marcar en la edición actual?", {"extern-new"}),
    ("simple", "¿Qué aviso ayuda a localizar cambios de destrucción al final de un bloque?", {"tail-lint"}),
    ("simple", "¿Se puede formar un préstamo global mutable sin poner un símbolo visible?", {"static-hidden"}),
    ("simple", "¿Qué requisito tiene el modificador de mutabilidad de un nombre extraído en un patrón?", {"match-mut"}),
    ("joint", "¿Qué pasaba con el temporal de la condición durante la alternativa antes y qué pasa ahora?", {"if-old","if-new"}),
    ("joint", "¿Qué cambia en la vida del resultado intermedio al terminar un bloque y cómo detectar el cambio?", {"tail-new","tail-lint"}),
    ("joint", "¿Por qué mi función llamada gen dejó de compilar y cómo mantengo ese nombre?", {"gen-new","gen-fix"}),
    ("joint", "¿Qué debo marcar en el bloque de interfaz externa y cómo puedo declarar segura una función dentro?", {"extern-new","extern-items"}),
    ("joint", "¿A qué nivel se prohíbe referenciar el global mutable y puede dispararse sin escribir el símbolo?", {"static-lint","static-hidden"}),
    ("joint", "¿Cuándo se pueden escribir modificadores de los nombres ligados y patrones de préstamo?", {"match-mut","match-ref"}),
)


def greedy(ranked, cap):
    ids, used = [], 0
    for row in ranked:
        size = len(packet(row))
        if used+size <= cap:
            used += size
            ids.append(row.rid)
    return ids, used


def evaluate(e5):
    totals = {}
    e5.precompute("passage", (r.body for r in ROWS))
    e5.precompute("query", (q for _,q,_ in CASES))
    payload = {r.rid:r for r in ROWS}
    for seed in SEEDS:
        runs = {}
        for arm, provider in (("hash384",HashEmbeddingProvider(384)),("e5",e5)):
            e5.role = "passage"
            db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=provider)
            try:
                for r in stream(seed, originals=ROWS):
                    db.add(MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime(2026,12,16), content=r.body,
                                        metadata={"source":r.source}), alone=True)
                e5.role = "query"
                for kind,q,wanted in CASES:
                    ranked = [payload[r.id] for r in db.search(q,top_k=5,record_access=False)]
                    for cap in (355,525):
                        found = {r.rid for r in ranked}&wanted
                        for name,(ids,size) in (("coverage",flat_coverage(q,ranked,cap)[:2]),
                                               ("greedy",greedy(ranked,cap))):
                            assert size<=cap
                            useful=set(ids)&wanted
                            baseline=runs.setdefault((q,cap),useful)
                            totals.setdefault(f"{cap}-{kind}-{arm}-{name}",Counter()).update(
                                cases=1, expected=len(wanted), evidence=len(useful),
                                complete=useful==wanted, candidate=len(found),
                                feasible=ceiling(ROWS,wanted,cap), candidate_feasible=ceiling(ranked,wanted,cap),
                                gained=len(useful-baseline), lost=len(baseline-useful))
            finally:
                db.close()
    return totals


if __name__ == "__main__":
    print(json.dumps(evaluate(LocalE5(Path(sys.argv[1]))),sort_keys=True,indent=2))
