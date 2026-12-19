"""The cognitive engine's associations (docs/DOT_ASSOCIATIONS_PROTOCOL_2026-12-19.md): kept apart from the reports,
one per set of memories, gone with what they join, and brought by recall after its own selection, never in its place."""
import json

import pytest

from src.infinito3 import mcp_server, remote_cognition as cognition
from src.infinito3.mcp_server import LINKED_HEADER, AgentMemory

KEY = bytes(range(32))
A, B, C, D = ("a" * 8 + "-0000-0000-0000-" + "0" * 12, "b" * 8 + "-0000-0000-0000-" + "0" * 12,
              "c" * 8 + "-0000-0000-0000-" + "0" * 12, "d" * 8 + "-0000-0000-0000-" + "0" * 12)


@pytest.fixture
def folder(tmp_path):
    pytest.importorskip("cryptography")  # the engine's file is sealed; the recall tests below need nothing
    return tmp_path / "accounts" / "ana"


def cycle(run, hypotheses):
    return {"run": run, "kind": "cycle", "period": "2026-12-20", "summary": "Ciclo de asociaciones.",
            "hypotheses": hypotheses}


def join(ids, statement="Hablan de la misma salida en bici.", verdict="untested", hid="asoc-1"):
    return {"id": hid, "statement": statement, "falsifier": "Que fueran salidas distintas.", "verdict": verdict,
            "ids": list(ids)}


def report(folder, run, *hypotheses):
    return cognition.change(folder, KEY, "ana", lambda data: cognition.report(data, "ChatGPT", cycle(run, hypotheses)))


def kept(folder):
    return cognition.associations(cognition.read(folder, KEY, "ana"))


def test_an_association_is_kept_sealed_once_per_set_of_memories_and_refuting_it_removes_it(folder):
    report(folder, "c1", join([A, B]), {"id": "H1", "statement": "No es una asociación.", "ids": [A, C]})
    [first] = kept(folder)
    assert first["ids"] == sorted([A, B]) and first["statement"] == "Hablan de la misma salida en bici."
    assert first["run"] == "c1" and first["by"] == "ChatGPT"
    assert b"salida en bici" not in (folder / cognition.FILE).read_bytes()  # sealed with the reports
    # The same memories in another order, in a later run: replaced, not repeated.
    report(folder, "c2", join([B, A], "Son la misma ruta del sábado.", hid="asoc-9"))
    assert [a["statement"] for a in kept(folder)] == ["Son la misma ruta del sábado."]
    report(folder, "c3", join([A, B], "No lo eran.", verdict="refuted"))
    assert kept(folder) == []
    # Every report keeps its hypotheses as before, for the person's page.
    assert [len(r["hypotheses"]) for r in cognition.read(folder, KEY, "ana")["reviews"]] == [2, 1, 1]


@pytest.mark.parametrize("hypothesis", [
    join([A]),  # one memory joins nothing
    join([A, B, C, D, "e", "f", "g"]),  # more than 6
    join([A, B], statement=""),  # recall could not say why
    join([A, A]),  # the same memory twice
    {**join([A, B]), "id": "H-asoc"},  # the id must start with asoc
])
def test_what_is_not_an_association_is_not_kept(folder, hypothesis):
    report(folder, "c1", hypothesis)
    assert kept(folder) == []


def test_associations_outlive_the_reports_cut_and_are_themselves_cut_to_the_latest(folder, monkeypatch):
    monkeypatch.setattr(cognition, "MAX_REVIEWS", 2)
    report(folder, "c1", join([A, B]))
    report(folder, "c2", join([C, D], "Otra cosa."))
    report(folder, "c3")
    assert [r["run"] for r in cognition.read(folder, KEY, "ana")["reviews"]] == ["c2", "c3"]
    assert [a["run"] for a in kept(folder)] == ["c1", "c2"]
    monkeypatch.setattr(cognition, "MAX_ASSOCIATIONS", 1)
    report(folder, "c4", join([A, C], "La tercera."))
    assert [a["statement"] for a in kept(folder)] == ["La tercera."]


def test_forgetting_a_memory_removes_every_association_that_joins_it(folder):
    report(folder, "c1", join([A, B]), join([C, D], "Otra cosa.", hid="asoc-2"))
    changed = cognition.change(folder, KEY, "ana", lambda data: cognition.drop_citing(data, [B]))
    assert changed == 2  # the association and the hypothesis in its report
    assert [a["ids"] for a in kept(folder)] == [sorted([C, D])]


def test_a_secret_never_goes_in_an_association(folder):
    with pytest.raises(cognition.Refused, match="secret"):
        report(folder, "c1", join([A, B], "La contraseña del router es limonero-secreto-77"))
    assert kept(folder) == []


def test_the_engine_sees_how_many_there_are_and_the_server_can_turn_them_off(folder, monkeypatch):
    report(folder, "c1", join([A, B]))
    assert json.loads(cognition.follow_ups(cognition.read(folder, KEY, "ana")))["associations"] == 1
    assert cognition.associations_on()
    monkeypatch.setenv("INFINITO_ASSOCIATIONS", "off")
    assert not cognition.associations_on()


# recall: after its own selection, the few memories joined to a selected one, in scope

@pytest.fixture
def memory(tmp_path):
    memory = AgentMemory(str(tmp_path / "memory.db"))
    memory.remember("Salimos en bicicleta por los Almendrales el sábado.", kind="fact")
    memory.remember("Pinché la rueda trasera y no llevaba cámara de repuesto.", kind="fact")
    memory.remember("La reunión con Nacho es el martes por la tarde.", kind="decision")
    memory.remember("Decidimos comprar una bomba de aire pequeña para las rutas.", kind="decision")
    return memory


def ids(memory):
    return {r.content.split()[0]: r.id for r in memory.store.all()}


def test_recall_brings_after_its_selection_the_memories_joined_to_it(memory):
    i = ids(memory)
    links = [{"ids": [i["Salimos"], i["Pinché"]], "statement": "El pinchazo fue en esa salida."}]
    plain = memory.recall("bicicleta Almendrales", limit=1)
    told = memory.recall("bicicleta Almendrales", limit=1, links=links)
    assert LINKED_HEADER not in plain and told.startswith(plain)  # the selection is not changed
    selected, joined = told.split(LINKED_HEADER)
    assert "Almendrales" in selected and "Pinché" not in selected
    assert f'[{i["Pinché"]}]' in joined and f'  Joined to [{i["Salimos"]}]: El pinchazo fue en esa salida.' in joined
    assert "Nacho" not in told
    # With every memory in scope selected there is nothing to add.
    assert LINKED_HEADER not in memory.recall("bicicleta", links=links)


def test_a_joined_memory_outside_the_call_s_scope_or_forgotten_is_not_brought(memory):
    i = ids(memory)
    links = [{"ids": [i["Decidimos"], i["Pinché"]], "statement": "La bomba es por el pinchazo."}]
    # Asked only for decisions, a fact joined to one is out of scope.
    assert LINKED_HEADER not in memory.recall("bomba de aire rutas", limit=1, kind="decision", links=links)
    assert LINKED_HEADER in memory.recall("bomba de aire rutas", limit=1, links=links)
    memory.forget([i["Pinché"]])
    assert LINKED_HEADER not in memory.recall("bomba de aire rutas", limit=1, links=links)


def test_recall_brings_a_few_the_latest_associations_first_each_memory_once(memory):
    i = ids(memory)
    s = i["Salimos"]
    links = [{"ids": [s, i["Pinché"]], "statement": "uno"}, {"ids": [s, i["La"]], "statement": "dos"},
             {"ids": [s, i["Decidimos"]], "statement": "tres"}, {"ids": [s, i["Pinché"]], "statement": "cuatro"}]
    found = mcp_server._joined([r for r in memory.store.all() if r.id == s], memory.store.all(), links, 2)
    assert [(record.id, why) for record, _, why in found] == [(i["Pinché"], "cuatro"), (i["Decidimos"], "tres")]
    told = memory.recall("bicicleta Almendrales", limit=1, links=links)
    assert told.count("Joined to [") == 3 == mcp_server.LINKS_IN_RECALL  # Pinché once, with its latest reason
    assert "cuatro" in told and "uno" not in told
    long = [{"ids": [s, i["Pinché"]], "statement": "x" * 400}]
    assert "x" * mcp_server.LINK_CUT + "…" in memory.recall("bicicleta Almendrales", limit=1, links=long)
