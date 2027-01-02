"""DEV only; no personal memories and no external model.
pytest -s tests/test_dot_association_relevance_dev1_v3.py
"""
from types import SimpleNamespace
import re

import pytest

from observatory.dot_association_relevance_dev1 import query_joined
from src.infinito3 import mcp_server as m
from src.infinito3.adaptive_context import PRETOKEN


def row(i, text):
    return SimpleNamespace(id=i, content=text)


def edge(a, b, why):
    return {"ids": [a, b], "statement": why}


def target_ids(rows):
    return [r.id for r, _, _ in rows]


def test_mixed_anchors_keep_indirect_evidence_and_drop_offtopic_edge():
    a, b, c, d = (row("a", "Revisión de la caldera del sótano."),
                  row("b", "La junta se substituyó el jueves."),
                  row("c", "Suscripción anual del periódico."),
                  row("d", "Importe de la portada: ciento veinte euros."))
    scope = [a, b, c, d]
    links = [edge("a", "b", "La sustitución fue durante esa revisión."),
             edge("c", "d", "El precio es el de la suscripción.")]
    assert target_ids(m._joined([a, c], scope, links)) == ["d", "b"]
    assert target_ids(query_joined("¿Qué se hizo a la caldera?", [a, c], scope, links)) == ["b"]


def test_no_lexical_anchor_falls_back_and_retains_indirect_detail():
    a, b, c = row("a", "El vehículo está cubierto por tres años."), row("b", "Hasta junio."), row("c", "Planta baja.")
    links = [edge("a", "b", "Fecha del fin de cobertura.")]
    for q in ["¿Cuándo vence la garantía?", "", "¿Qué?"]:
        assert query_joined(q, [a], [a, b, c], links) == m._joined([a], [a, b, c], links)


def test_scope_no_recursion_no_duplicate_and_maximum():
    scope = [row(i, "Caldera revisión" if i == "a" else "Detalle " + i) for i in "abcdef"]
    links = [edge("b", "c", "no second hop"),
             edge("a", "unknown", "forgotten or out of scope"),
             edge("a", "b", "older"),
             edge("a", "d", "third"),
             edge("a", "e", "second"),
             edge("a", "b", "newest")]
    for cap in [1, 2, 3]:
        got = query_joined("caldera", scope[:1], scope, links, cap)
        assert target_ids(got) == ["b", "e", "d"][:cap]
        assert got[0][2] == "newest"
    assert query_joined("caldera", scope, scope, links) == []
    assert query_joined("caldera", scope[:1], scope[:1], links) == []


# Controlled non-promotion cases: a same-topic unrelated edge may survive;
# a paraphrased useful anchor can be dropped when another has literal support.
# These are explicit limitations, not regressions hidden by aggregate metrics.
def test_known_limits_are_observable():
    a, b, c, d = (row("a", "El vehículo está cubierto tres años."),
                  row("b", "Se acaba en junio."),
                  row("c", "Garantía del televisor en curso."),
                  row("d", "El mando fue sustituido."))
    links = [edge("a", "b", "Vencimiento de cobertura."),
             edge("c", "d", "Parte de reparación.")]
    got = query_joined("¿Cuándo vence la garantía del coche?", [a, c], [a, b, c, d], links)
    assert target_ids(got) == ["d"]  # known loss: must not promote based on this heuristic
    print("CONTROL paraphrase mixed: legacy retains b; B drops b and retains d")


# Each case specifies a query, its required source texts by symbolic labels,
# and genuine same-event/update links. Other topic links can be sound yet
# irrelevant. Whole branch covers no real person.
CASES = (
    ("caldera", "¿Qué reparación quedó hecha en la caldera Toril?", (
        ("a", "Caldera Toril: el técnico revisó el equipo del almacén."),
        ("b", "La junta se cambió y el escape quedó sellado."),
        ("c", "Cuota del boletín Toril: se acordó una revisión anual."),
        ("d", "Se emitió un cargo de noventa euros."),
        ("e", "Almacén: aún no se midió la presión del circuito."),
    ), ("a", "b"), (("a", "b", "La junta fue cambiada durante la revisión de la caldera Toril."),
                    ("c", "d", "El cargo es de la cuota del boletín Toril."))),
    ("tren", "¿Por qué perdimos el tren Orbe?", (
        ("a", "El tren Orbe salía de la tercera vía a las ocho."),
        ("b", "Llegamos al andén después del cierre de puertas."),
        ("c", "Club Orbe: el tren decorativo figuraba en su catálogo."),
        ("d", "El modelo de exposición es de latón."),
        ("e", "El transporte alternativo era un autobús de reserva."),
    ), ("a", "b"), (("a", "b", "El cierre de puertas impidió embarcar en el tren Orbe."),
                    ("c", "d", "El modelo pertenece al catálogo del club."))),
    ("contradiction", "¿Qué horario tiene el taller Prisma y por qué cambió?", (
        ("a", "El taller Prisma abre los martes a las nueve según la circular antigua."),
        ("b", "El taller Prisma abre los martes a las diez según la nueva circular."),
        ("c", "La directora corrigió el horario por la inspección matinal."),
        ("d", "El taller Prisma vendió un banco de trabajo."),
        ("e", "El banco se entregó sin accesorios."),
    ), ("a", "b", "c"), (("a", "b", "La segunda circular modifica la primera."),
                         ("b", "c", "La nueva circular se debió a la inspección."),
                         ("d", "e", "Se trata de la misma venta."))),
    ("paraphrase", "¿Cuándo vence la garantía del coche Aster?", (
        ("a", "El vehículo Aster tiene cobertura de tres años."),
        ("b", "El contrato termina el dieciséis de junio."),
        ("c", "La garantía del televisor Aster se mantiene."),
        ("d", "El mando se reemplazó durante esa intervención."),
        ("e", "El taller entregó un duplicado de la factura."),
    ), ("a", "b"), (("a", "b", "El contrato da el fin de cobertura del vehículo Aster."),
                    ("c", "d", "El mando del televisor se reemplazó en garantía."))),
    ("same_topic", "¿Qué cuesta el cambio de batería del dron civil Lirio?", (
        ("a", "El taller de electrónica fijó el precio del cambio de batería Lirio."),
        ("b", "El presupuesto aprobado asciende a ciento veinte euros."),
        ("c", "Cambio de batería Lirio: anotamos el procedimiento de reciclaje."),
        ("d", "La batería retirada se entregó en un punto limpio."),
        ("e", "El equipo lleva un estuche de transporte."),
    ), ("a", "b"), (("a", "b", "El precio de ese presupuesto es ciento veinte euros."),
                    ("c", "d", "El punto limpio corresponde al reciclaje de batería."))),
    ("no_gold_link", "¿Qué color tiene la puerta del almacén Fanal?", (
        ("a", "La puerta del almacén Fanal es verde."),
        ("b", "El almacén Fanal cambió su sistema de inventario."),
        ("c", "La lista de existencias quedó en un archivador."),
        ("d", "La puerta de otra nave es azul."),
        ("e", "El encargado trabaja por la mañana."),
    ), ("a",), (("b", "c", "El archivador se usa para ese inventario."),)),
)


def count(packet):
    return len(PRETOKEN.findall(packet))


def included(packet):
    return set(re.findall(r"^\[([0-9a-f-]{36})\]", packet, flags=re.MULTILINE))


def link_section(rows):
    if not rows:
        return ""
    lines = [m.LINKED_HEADER]
    for r, anchor, why in rows:
        why = why if len(why) <= m.LINK_CUT else why[:m.LINK_CUT].rstrip() + "…"
        lines += [m._line(r), f"  Joined to [{anchor}]: {why}"]
    return "\n" + "\n".join(lines)


def test_natural_recall_equal_cap(tmp_path, monkeypatch):
    memory = m.AgentMemory(str(tmp_path / "synthetic.db"))
    try:
        # Distinct neutral filler makes the real default trigger top-20 rather
        # than the small-scope show-all path. No fixed manually chosen ranking.
        keys = {}
        for case, _, rows, _, _ in CASES:
            for label, content in rows:
                memory.remember(content, kind="fact")
                keys[(case, label)] = content
        for n in range(160):
            memory.remember(f"Inventario ficticio de embalaje número {n}: lote archivado.", kind="fact")
        scope = memory.store.recall_rows()
        if len(scope) <= m.SHOW_ALL_UP_TO:
            pytest.fail(f"fixture did not trigger natural top-k: {len(scope)}")
        ids = {r.content: r.id for r in scope}
        assert all(v in ids for v in keys.values())
        links = [edge(ids[keys[(case, a)]], ids[keys[(case, b)]], why)
                 for case, _, _, _, edges in CASES for a, b, why in edges]
        totals = {arm: {"gold": 0, "complete": 0, "irrelevant_joined": 0, "cost": 0}
                  for arm in "RAB"}
        legacy = m._joined
        critical_losses = []
        for case, query, _, gold, _ in CASES:
            required = {ids[keys[(case, label)]] for label in gold}
            base = memory.recall(query)
            base_ids = included(base)
            a = memory.recall(query, links=links)
            assert a.startswith(base)
            cap = count(a)

            # R is the current no-link retriever, with larger limit only when
            # the full next packet still fits the same PRETOKEN cap.
            r = base
            for k in range(m.RECALL_TOP_K + 1, m.SHOW_ALL_UP_TO + 1):
                expanded = memory.recall(query, limit=k)
                if count(expanded) > cap:
                    break
                r = expanded

            def bounded(selected, current_scope, current_links, most=m.LINKS_IN_RECALL):
                candidates = query_joined(query, selected, current_scope, current_links, most)
                kept = []
                for item in candidates:
                    if count(base + link_section(kept + [item])) <= cap:
                        kept.append(item)
                return kept

            with monkeypatch.context() as patch:
                patch.setattr(m, "_joined", bounded)
                b = memory.recall(query, links=links)
            assert m._joined is legacy and b.startswith(base)
            assert all(count(packet) <= cap for packet in (r, a, b))
            case_metrics = {}
            for arm, packet in zip("RAB", (r, a, b)):
                found = included(packet)
                joined_only = found - base_ids if arm != "R" else set()
                v = {"gold": len(required & found), "complete": int(required <= found),
                     "irrelevant_joined": len(joined_only - required), "cost": count(packet)}
                case_metrics[arm] = v
                for field, value in v.items():
                    totals[arm][field] += value
            missing = (required & included(a)) - included(b)
            if missing:
                critical_losses.append((case, sorted(missing)))
            print(case, "required", len(required), "cap", cap, "metrics", case_metrics)
        print("DEV1_RESULTS", totals, "critical_losses", critical_losses)
        # Evaluation deliberately reports losses without rewriting the gate or
        # turning a known negative result into a failing CI infrastructure job.
        # The protocol blocks promotion if there is ANY loss.
        assert totals["A"]["cost"] >= totals["B"]["cost"]
    finally:
        memory.close()
