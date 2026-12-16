"""MAM-v1 DEV diagnostic. No production integration, models or CONFIRM."""
from dataclasses import dataclass
from datetime import datetime
import json

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore, HashEmbeddingProvider
from infinito3.types import MemoryKind, MemoryRecord, MemoryStatus


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    intent: str
    records: tuple
    required: frozenset
    edge: tuple | None = None  # source, target, type, independently annotated support


def case(name, query, intent, anchor, needed, decoy, edge=None, extra=()):
    return Case(name, query, intent, (("a", anchor), ("b", needed), ("d", decoy), *extra),
                frozenset(("a", "b")), edge)


CASES = (
    case("new_date", "fecha presentación Faro", "supersedes", "Fecha presentación Faro: martes.",
         "Corrección acordada: pásala al jueves.", "Fecha presentación Faro del año pasado.",
         ("a", "b", "supersedes", True)),
    case("dependent_prep", "fecha piloto Duna", "depends", "Fecha piloto Duna: miércoles.",
         "El ensayo técnico se hace la víspera.", "Fecha piloto Duna que figura en las notas antiguas.",
         ("a", "b", "depends", True)),
    case("past_amount", "presupuesto proyecto Pino", "supersedes", "Presupuesto proyecto Pino: 1200 euros ahora.",
         "La cifra aprobada antes de la revisión era 950 euros.", "Presupuesto proyecto Pino visible en el panel.",
         ("a", "b", "supersedes", True)),
    case("same_scope_unsupported", "responsable despliegue Sur", "supersedes",
         "Responsable despliegue Sur: Eva.", "Despliegue Sur: Eva sustituye a Leo.",
         "Apuntes de otro trimestre.", ("a", "x", "supersedes", False),
         (("x", "Sur: Hugo atiende la compra de licencias."),)),
    case("valid_but_wrong_intent", "fecha presentación Ámbar", "supersedes",
         "Fecha presentación Ámbar: lunes.", "Presentación Ámbar: nueva fecha, jueves.",
         "Reunión de proveedores.", ("a", "x", "depends", True),
         (("x", "El refrigerio se prepara el día anterior."),)),
    case("no_edge", "responsable revisión Bruma", "supersedes", "Responsable revisión Bruma: Isa.",
         "Revisión Bruma: Isa reemplaza a Luis.", "El material reutilizado está en el almacén."),
    case("plausible_bad_annotation", "motivo retraso entrega Río", "depends",
         "Motivo retraso entrega Río: materiales.", "Retraso entrega Río: el proveedor no tiene stock.",
         "Reunión del equipo para la semana próxima.", ("a", "x", "depends", True),
         (("x", "Río: el transporte del envío anterior falló por lluvia."),)),
    case("alternate_support", "fecha revisión Niebla", "supersedes", "Fecha revisión Niebla: viernes.",
         "Revisión Niebla: el cambio al viernes está también en el acta.",
         "Disponibilidad del equipo.", ("a", "b", "supersedes", True)),
)


def evaluate(c, budget=2):
    store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        for key, content in c.records:
            store.add(MemoryRecord(content, MemoryKind.EPISODIC, 0.5, id=key,
                                  created_at=datetime(2026, 12, 1),
                                  updated_at=datetime(2026, 12, 1)), alone=True)
        baseline = tuple(r.id for r in store.search(c.question, top_k=budget, record_access=False))
        def expand(gated):
            if not c.edge or not baseline:
                return baseline
            anchor, neighbor, relation, supported = c.edge
            target = store.get(neighbor)
            if baseline[0] != anchor or target is None or target.status is not MemoryStatus.ACTIVE:
                return baseline
            if gated and (relation != c.intent or not supported):
                return baseline
            return tuple(dict.fromkeys((anchor, neighbor, *baseline)))[:budget]
        return baseline, expand(False), expand(True)
    finally:
        store.close()


def report():
    rows = []
    for c in CASES:
        ranked = evaluate(c)
        hits = [c.required <= set(ids) for ids in ranked]
        rows.append({"case": c.name, "ranked": ranked, "complete": hits})
    return {"arms": ["hybrid", "forced", "gated"],
            "coverage": [sum(r["complete"][i] for r in rows) for i in range(3)],
            "lost_baseline_hits": [sum(r["complete"][0] and not r["complete"][i] for r in rows)
                                   for i in range(3)], "rows": rows}


def test_mam_link_gate_contract():
    results = {r["case"]: r for r in report()["rows"]}
    assert len(results) == len(CASES)
    assert all(len(set(ids)) <= 2 and len(ids) == len(set(ids)) for r in results.values()
               for ids in r["ranked"])
    for name in ("same_scope_unsupported", "valid_but_wrong_intent", "no_edge"):
        baseline, _, gated = results[name]["ranked"]
        assert gated == baseline


def test_mam_links_can_help_and_bad_annotations_still_hurt():
    results = {r["case"]: r for r in report()["rows"]}
    assert results["new_date"]["complete"] == [False, True, True]
    assert results["plausible_bad_annotation"]["complete"] == [True, False, False]


if __name__ == "__main__":
    test_mam_link_gate_contract()
    test_mam_links_can_help_and_bad_annotations_still_hurt()
    print(json.dumps(report(), indent=2))
