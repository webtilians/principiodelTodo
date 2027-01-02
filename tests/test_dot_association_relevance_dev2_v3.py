"""Fresh synthetic DEV2 cases, no real data, no production mutation."""
import os

import pytest

from observatory.dot_association_relevance_dev1 import query_joined
from observatory.dot_association_relevance_dev2 import semantic_joined, soft_joined
from src.infinito3 import mcp_server as m
from src.infinito3.semantic import ranker_from
from tests.test_dot_association_relevance_dev1_v3 import count, edge, included, link_section, row, target_ids


def test_soft_recovers_mixed_paraphrase_but_does_not_assert_precision():
    a, b, c, d = (row("a", "El vehículo está cubierto tres años."),
                  row("b", "Se acaba en junio."),
                  row("c", "Garantía del televisor en curso."),
                  row("d", "El mando fue sustituido."))
    links = [edge("a", "b", "Vencimiento de cobertura."),
             edge("c", "d", "Parte de reparación.")]
    assert target_ids(soft_joined("¿Cuándo vence la garantía del coche?", [a, c], [a, b, c, d], links)) == ["d", "b"]


def test_semantic_scope_duplicates_and_no_recursion():
    class ReverseRanker:
        def rank(self, query, texts):
            return list(reversed(range(len(texts))))
    scope = [row(i, "text " + i) for i in "abcde"]
    links = [edge("a", "b", "one"), edge("a", "b", "again"),
             edge("b", "c", "second hop"), edge("a", "missing", "out of scope"),
             edge("a", "d", "two"), edge("a", "e", "three")]
    for cap in (1, 2, 3):
        got = semantic_joined("unknown query", scope[:1], scope, links, ReverseRanker(), cap)
        assert set(target_ids(got)) <= {"b", "d", "e"}
        assert len(set(target_ids(got))) == len(got) == cap
        assert all(anchor == "a" for _, anchor, _ in got)


# Symbolic labels are only used by the evaluator. None are in query or ranker input.
CASES = (
    ("repair", "Why did the refrigeration cabinet Vega stop working?", (
        ("a", "The Vega refrigeration cabinet stopped cooling on Friday."),
        ("b", "A corroded terminal interrupted the compressor supply."),
        ("c", "Vega newsletter stopped appearing on Friday."),
        ("d", "The editorial team took its annual break."),
        ("e", "The replacement cabinet is still in storage."),
    ), ("a", "b"), (("a", "b", "The corroded terminal caused the cabinet failure."),
                    ("c", "d", "The break explains the newsletter interruption."))),
    ("booking", "¿Está reservado el salón Cerezo o sigue pendiente?", (
        ("a", "Lucía pidió reservar el salón Cerezo el jueves."),
        ("b", "El establecimiento respondió que no podía garantizarlo todavía."),
        ("c", "El salón Cerezo de la exposición ya tiene cuadros colocados."),
        ("d", "Se confirmó el transporte de los cuadros el lunes."),
        ("e", "Quedó pendiente la llamada de confirmación de la sala."),
    ), ("a", "b", "e"), (("a", "b", "La respuesta corresponde a la solicitud."),
                         ("b", "e", "La reserva necesita confirmación."),
                         ("c", "d", "El transporte es para la exposición."))),
    ("multilingual", "¿Qué se rompió en la salida de kayak del lago Luma?", (
        ("a", "Excursión en kayak por el lago Luma el domingo."),
        ("b", "The left paddle snapped halfway across the lake."),
        ("c", "Luma is the name of the cafe near the water."),
        ("d", "They replaced their espresso machine."),
        ("e", "No se notificaron daños en la embarcación."),
    ), ("a", "b", "e"), (("a", "b", "The paddle failure happened during the Luma kayak outing."),
                         ("a", "e", "La embarcación no resultó dañada en la salida."),
                         ("c", "d", "The appliance belongs to the cafe."))),
    ("homonym", "¿Qué versión del programa Delta corrigió el error del exportador?", (
        ("a", "Programa Delta: en la versión 3 el exportador truncaba los archivos."),
        ("b", "La versión 4 corrigió la escritura parcial del fichero."),
        ("c", "Delta es también el barco que exporta mercancía desde el puerto."),
        ("d", "El manifiesto de carga se firmó el viernes."),
        ("e", "El exportador del programa todavía no admite vídeo."),
    ), ("a", "b", "e"), (("a", "b", "La versión 4 rectifica el fallo anterior."),
                         ("b", "e", "La corrección no añadió vídeo."),
                         ("c", "d", "El manifiesto corresponde al barco Delta."))),
    ("conflict", "¿Qué dicen las dos fuentes sobre el límite de peso del remolque Nube?", (
        ("a", "El distribuidor indica un máximo de quinientos kilos para Nube."),
        ("b", "La ficha oficial indica cuatrocientos kilos para ese mismo remolque."),
        ("c", "Debemos comprobar qué configuración corresponde al certificado."),
        ("d", "El remolque Nube se fotografió con toldo."),
        ("e", "El toldo pesa veinte kilos."),
    ), ("a", "b", "c"), (("a", "b", "Las fuentes discrepan sobre el mismo límite."),
                         ("b", "c", "La discrepancia exige verificar configuración."),
                         ("d", "e", "Es el accesorio que aparece en la fotografía."))),
    ("offtopic", "¿De qué color es la carcasa de la impresora Ficus?", (
        ("a", "La carcasa de la impresora Ficus es gris."),
        ("b", "La impresora Ficus se cambió de despacho."),
        ("c", "La recogida del equipo fue a las once."),
        ("d", "La impresora Ficus necesita un cartucho."),
        ("e", "El cartucho de recambio está en el cajón."),
    ), ("a",), (("b", "c", "La recogida se refiere al traslado."),
                 ("d", "e", "El repuesto corresponde a esa impresora."))),
    ("dense", "¿Qué se decidió sobre la fecha y el lugar de la demostración Olivo?", (
        ("a", "Demostración Olivo: proponemos fecha de martes y sala central."),
        ("b", "Se aplazó al jueves porque el ponente no podía venir."),
        ("c", "La sala cambió al edificio norte por obras."),
        ("d", "La sala tiene un proyector averiado."),
        ("e", "El ponente envió el borrador de las diapositivas."),
        ("f", "La reparación del proyector no afecta a la nueva sede."),
    ), ("a", "b", "c"), (("a", "b", "El aplazamiento cambia la fecha propuesta."),
                         ("a", "c", "El cambio de sala modifica el lugar propuesto."),
                         ("a", "d", "La sala anterior tenía un proyector averiado."),
                         ("a", "e", "El borrador es para esa presentación."),
                         ("d", "f", "La reparación corresponde a la sede anterior."))),
)


@pytest.mark.parametrize("backend", ["hash", "semantic"])
def test_dev2_natural_recall_equal_cap(tmp_path, monkeypatch, backend):
    ranker = ranker_from(os.environ.get("DOT_DEV2_MODEL")) if backend == "semantic" else None
    if backend == "semantic" and ranker is None:
        if os.environ.get("DOT_DEV2_REQUIRE_MODEL") == "1":
            pytest.fail("semantic model was required but unavailable")
        pytest.skip("local semantic model was not supplied")
    memory = m.AgentMemory(str(tmp_path / "synthetic.db"), ranker=ranker)
    try:
        keys = {}
        for case, _, rows, _, _ in CASES:
            for label, content in rows:
                memory.remember(content, kind="fact")
                keys[(case, label)] = content
        for n in range(160):
            memory.remember(f"Expediente ficticio de embalaje número {n}: lote archivado.", kind="fact")
        scope = memory.store.recall_rows()
        assert len(scope) > m.SHOW_ALL_UP_TO
        ids = {r.content: r.id for r in scope}
        assert all(v in ids for v in keys.values())
        links = [edge(ids[keys[(case, a)]], ids[keys[(case, b)]], why)
                 for case, _, _, _, edges in CASES for a, b, why in edges]
        arms = "RABC" + ("D" if ranker else "")
        totals = {arm: {"gold": 0, "complete": 0, "irrelevant_joined": 0, "cost": 0}
                  for arm in arms}
        critical_losses = {arm: [] for arm in arms[2:]}
        for case, query, _, gold, _ in CASES:
            required = {ids[keys[(case, label)]] for label in gold}
            base = memory.recall(query)
            base_ids = included(base)
            a = memory.recall(query, links=links)
            assert a.startswith(base)
            cap = count(a)
            r = base
            for k in range(m.RECALL_TOP_K + 1, m.SHOW_ALL_UP_TO + 1):
                expanded = memory.recall(query, limit=k)
                if count(expanded) > cap:
                    break
                r = expanded
            packets = {"R": r, "A": a}
            for arm in arms[2:]:
                def bounded(selected, current_scope, current_links, most=m.LINKS_IN_RECALL):
                    if arm == "B":
                        candidates = query_joined(query, selected, current_scope, current_links, most)
                    elif arm == "C":
                        candidates = soft_joined(query, selected, current_scope, current_links, most)
                    else:
                        candidates = semantic_joined(query, selected, current_scope, current_links, ranker, most)
                    kept = []
                    for item in candidates:
                        if count(base + link_section(kept + [item])) <= cap:
                            kept.append(item)
                    return kept

                with monkeypatch.context() as patch:
                    patch.setattr(m, "_joined", bounded)
                    packets[arm] = memory.recall(query, links=links)
            case_metrics = {}
            for arm, packet in packets.items():
                assert count(packet) <= cap
                if arm != "R":
                    assert packet.startswith(base)
                found = included(packet)
                joined_only = found - base_ids if arm != "R" else set()
                v = {"gold": len(required & found), "complete": int(required <= found),
                     "irrelevant_joined": len(joined_only - required), "cost": count(packet)}
                case_metrics[arm] = v
                for field, value in v.items():
                    totals[arm][field] += value
                if arm in critical_losses:
                    missing = (required & included(a)) - found
                    if missing:
                        critical_losses[arm].append((case, sorted(missing)))
            print("DEV2_CASE", backend, case, "required", len(required), "cap", cap, "metrics", case_metrics)
        print("DEV2_RESULTS", backend, totals, "critical_losses", critical_losses)
    finally:
        memory.close()
