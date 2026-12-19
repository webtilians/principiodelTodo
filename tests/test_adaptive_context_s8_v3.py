"""S8 of #365: the status kind, the status view (CS) and short ids (CSI), with the observatory's writer and audit.

The functional checks of docs/ADAPTIVE_CONTEXT_S8_PROTOCOL.md. S7's checks (test_adaptive_context_v3.py and
test_adaptive_context_s7_v3.py) must pass unchanged beside these.
"""
import json
import random
import subprocess
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path

import pytest

from src.infinito3 import adaptive_context, mcp_server
from src.infinito3.adaptive_context import EMPTY, SHORT_ID, _short_ids, select
from src.infinito3.mcp_server import KINDS, AgentMemory, _is_about
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from tests.test_adaptive_context_v3 import FLAG, Ranker, count, fill, items, memory, tables

ROOT = Path(__file__).resolve().parents[1]
MASTER_KINDS = ("fact", "decision", "agreement", "pending", "proposal", "assumption", "to_verify")
REFUSAL = "Not stored: kind must be one of fact, decision, agreement, pending, proposal, assumption, to_verify."


def note(m, text, kind, project, day):
    answer = m.remember(text, kind=kind, project=project, date=(date(2026, 1, 1) + timedelta(days=day)).isoformat())
    assert answer.startswith("Remembered"), answer
    return answer.split()[2].rstrip(".")


# 1. Flag off.

def test_with_the_flag_off_status_is_refused_and_nothing_else_changes(tmp_path, monkeypatch):
    m, _ = memory(tmp_path, monkeypatch, on=False)
    assert m.remember("Día 5, proyecto Jade. Fase de seguimiento.", kind="status", project="Jade") == REFUSAL
    assert "Item 1: " + REFUSAL in m.remember_many([{"statement": "Fase de cierre.", "kind": "status"}],
                                                    project="Jade")
    assert m.store.all() == [] and tables(m.store) == tables(SQLiteCognitiveMemoryStore.from_bytes(
        None, HashEmbeddingProvider(64)))
    assert KINDS == MASTER_KINDS and mcp_server.OPEN_KINDS == ("pending", "to_verify")
    listed = "fact, decision, agreement, pending, proposal, assumption"
    assert listed in mcp_server.INSTRUCTIONS and "status" not in mcp_server.INSTRUCTIONS
    assert all("kind" not in text or "status" not in text for text in mcp_server.TOOL_DESCRIPTIONS.values())
    m.close()


def test_other_values_of_the_flag_refuse_status(tmp_path, monkeypatch):
    for value in ("", "1", "true", "yes", "off"):
        monkeypatch.setenv(FLAG, value)
        m = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)))
        assert m.remember("Fase de cierre.", kind="status", project="Jade") == REFUSAL
        m.close()


# 2. Flag on.

def test_with_the_flag_on_status_is_stored_as_fact_would_be(tmp_path, monkeypatch):
    monkeypatch.setenv(FLAG, "on")
    kept = {}
    for kind in ("status", "fact"):
        m = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)))
        answer = m.remember("Día 5, proyecto Jade. Fase de seguimiento.", kind=kind, source="notas",
                            project="Jade", date="2026-01-06", author="tests")
        assert answer.startswith("Remembered as ")
        (record,) = m.store.all()
        kept[kind] = record
        m.close()
    assert kept["status"].metadata["kind"] == "status" and kept["fact"].metadata["kind"] == "fact"
    assert kept["status"].content == kept["fact"].content

    def rest(record):
        return {k: v for k, v in record.metadata.items() if k != "kind"}

    assert rest(kept["status"]) == rest(kept["fact"])
    fields = ("kind", "importance", "confidence", "status", "supersedes_id", "fact_subject", "fact_predicate",
              "fact_value")
    assert [getattr(kept["status"], f) for f in fields] == [getattr(kept["fact"], f) for f in fields]
    m = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)))
    assert m.remember_many([{"statement": "Fase de cierre.", "kind": "status"},
                            {"statement": "Falta: medir el consumo.", "kind": "pending"}],
                           project="Jade").startswith("Remembered 2 of 2.")
    assert sorted(r.metadata["kind"] for r in m.store.all()) == ["pending", "status"]
    m.close()


def test_device_notes_still_refuse_status(monkeypatch):
    from datetime import datetime, timezone

    from src.infinito3 import remote_device_api

    monkeypatch.setenv(FLAG, "on")
    now = datetime(2026, 1, 6, tzinfo=timezone.utc)
    event = {"capability": "note", "type": "note", "payload": {"text": "Fase de cierre.", "kind": "status"},
             "from": now, "to": now}
    with pytest.raises(remote_device_api.Refused) as refused:
        remote_device_api._act(event, digest="d", client_id="c", folder=Path("."), key=b"k", account="a",
                               device="pc", lang="es", pace=None, use=None, now=0.0)
    assert "status" not in str(refused.value.args)


def test_overview_counts_a_status_under_its_project_and_no_kind(tmp_path, monkeypatch):
    m, _ = memory(tmp_path, monkeypatch)
    note(m, "Día 5, proyecto Jade. Fase de seguimiento.", "status", "Jade", 5)
    note(m, "Día 6, proyecto Jade. Falta: lijar la mesa.", "pending", "Jade", 6)
    shown = m.overview()
    assert "Jade" in shown and "status" not in shown.casefold().replace("estado", "")
    m.close()


# 3. The status view.

def account(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    ids = {}
    ids["a_old"] = note(m, "Día 2, proyecto Ámbar. Fase de diseño.", "status", "Ámbar", 2)
    ids["a_new"] = note(m, "Día 9, proyecto Ámbar. Fase de pruebas.", "status", "Ámbar", 9)
    for k in range(7):
        ids[f"a_open{k}"] = note(m, f"Día {3 + k}, proyecto Ámbar. Falta: tarea {k}.",
                                 "pending" if k % 2 else "to_verify", "Ámbar", 3 + k)
    ids["a_fact"] = note(m, "Día 12, proyecto Ámbar. Llegó la factura.", "fact", "Ámbar", 12)
    ids["b_fact"] = note(m, "Día 14, proyecto Berilo. Llegó el pedido.", "fact", "Berilo", 14)
    ids["c_status"] = note(m, "Día 7, proyecto Cuarzo. Fase de cierre.", "status", "Cuarzo", 7)
    ids["untagged"] = note(m, "Día 13, sin proyecto. Fase de nada.", "status", None, 13)
    ids["d_open"] = note(m, "Día 4, proyecto Diorita. Pendiente: llamar.", "pending", "Diorita", 4)
    return m, ranker, ids


def test_the_status_view_gives_the_newest_status_and_open_items_newest_project_first(tmp_path, monkeypatch):
    m, ranker, ids = account(tmp_path, monkeypatch)
    found = select(m.store, ranker, "¿Qué hago ahora?", count=count, view="status")
    assert found.projects == () and found.resolved_by == ""
    expected = (["a_new"] + [f"a_open{k}" for k in (6, 5, 4, 3, 2)]  # Ámbar: day 9, newest
                + ["c_status"]                                        # Cuarzo: day 7
                + ["d_open"])                                         # Diorita: day 4
    assert found.status == tuple(ids[k] for k in expected)
    for absent in ("a_old", "a_open0", "a_open1", "a_fact", "b_fact", "untagged"):
        assert ids[absent] not in found.status
    overview = select(m.store, ranker, "¿Qué hago ahora?", count=count)
    assert overview.status != found.status and ids["b_fact"] in overview.status
    m.close()


def test_a_project_with_only_facts_gives_nothing_and_an_empty_view_is_empty(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    note(m, "Día 3, proyecto Berilo. Llegó el pedido.", "fact", "Berilo", 3)
    note(m, "Día 4, sin proyecto. Falta: algo.", "pending", None, 4)
    found = select(m.store, ranker, "¿Qué hago ahora?", count=count, view="status")
    assert found.status == () and len(found.ids) == 2
    m.close()


# 4. The resume rule.

def test_resume_takes_the_first_project_of_the_status_view(tmp_path, monkeypatch):
    m, ranker, ids = account(tmp_path, monkeypatch)
    # C7 resumes Berilo, whose fact is the newest tagged memory; the status view starts with Ámbar.
    c7 = select(m.store, ranker, "Seguimos", count=count)
    cs = select(m.store, ranker, "Seguimos", count=count, view="status")
    assert c7.projects == ("Berilo",) and c7.resolved_by == "resume"
    assert cs.projects == ("Ámbar",) and cs.resolved_by == "resume" and cs.status == ()
    m.close()


def test_resume_falls_back_to_c7_when_the_view_is_empty(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    note(m, "Día 3, proyecto Berilo. Llegó el pedido.", "fact", "Berilo", 3)
    note(m, "Día 5, proyecto Cuarzo. Llegó la factura.", "decision", "Cuarzo", 5)
    for view in ("overview", "status"):
        assert select(m.store, ranker, "Seguimos", count=count, view=view).projects == ("Cuarzo",)
    assert select(m.store, ranker, "¿Qué hago ahora?", count=count, view="status").projects == ()
    m.close()


# 5. Equality where the query names a tagged project.

def test_cs_equals_c7_whenever_the_query_names_a_tagged_project(tmp_path, monkeypatch):
    names = ["Ámbar", "Berilo", "Cuarzo", "Diorita", "Jade"]
    kinds = list(MASTER_KINDS) + ["status", None]
    for seed in range(6):
        rng = random.Random(f"S8-equality-{seed}")
        m, ranker = memory(tmp_path / str(seed), monkeypatch)
        for k in range(rng.randint(5, 40)):
            project = rng.choice(names + [None])
            kind = rng.choice(kinds)
            text = f"Día {k}, proyecto {project or 'ninguno'}. Nota {rng.randint(0, 10 ** 6)} {rng.choice(names)}."
            if kind or project:
                note(m, text, kind, project, rng.randint(1, 99))
            else:
                assert m.remember(text).startswith("Remembered")
        tagged = sorted({r.metadata.get("project") for r in m.store.all() if r.metadata.get("project")})
        for name in tagged:
            for query in (f"¿Qué me falta en {name}?", f"Seguimos con {name}", f"{name.casefold()} y Berilo"):
                for budget in (60, 200, 2000):
                    c7 = select(m.store, ranker, query, count=count, budget=budget)
                    cs = select(m.store, ranker, query, count=count, budget=budget, view="status")
                    assert c7.resolved_by == cs.resolved_by == "name"
                    assert (cs.rendered, cs.ids, cs.tokens, cs.projects) == (c7.rendered, c7.ids, c7.tokens,
                                                                             c7.projects)
        m.close()


# 6. Short ids.

def test_short_ids_are_unique_prefixes_extended_past_a_shared_one():
    ids = ["abcdefgh-1111", "abcdefgh-1112", "abcdefgx-0000", "zz", "12345678-aaaa"]
    short = _short_ids(ids)
    assert short["12345678-aaaa"] == "12345678" and short["zz"] == "zz"
    assert short["abcdefgh-1111"] == "abcdefgh-1111" and short["abcdefgh-1112"] == "abcdefgh-1112"
    assert short["abcdefgx-0000"] == "abcdefgx"
    assert len(set(short.values())) == len(ids)
    for one, prefix in short.items():
        assert one.startswith(prefix) and len(prefix) >= min(SHORT_ID, len(one))
        assert [other for other in ids if other.startswith(prefix)] == [one]
    rng = random.Random("S8-short")
    many = [uuid.UUID(int=rng.getrandbits(128)).hex[:10] for _ in range(3000)]
    short = _short_ids(many)
    assert len(set(short.values())) == len(set(many))
    assert all([o for o in many if o.startswith(s)] == [f] for f, s in short.items())


def test_the_packet_shows_short_ids_that_map_back_one_to_one(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    rng = random.Random("S8-shared")
    shared = "5ba1e5ba"  # every id starts the same, so each short id must go past it

    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(shared + "%024x" % rng.getrandbits(96)))
    fill(m)
    stored = {r.id: r for r in m.store.all()}
    assert all(i.startswith(shared) for i in stored)
    found = select(m.store, ranker, "¿Qué hago ahora?", count=count, view="status", ids="short")
    full = select(m.store, ranker, "¿Qué hago ahora?", count=count, view="status")
    assert found.ids and set(found.aliases.values()) == set(found.ids) and len(found.aliases) == len(found.ids)
    assert found.tokens < full.tokens and found.status == full.status
    entries = items(found)
    assert [found.aliases[e["id"]] for e in entries] == list(found.ids)
    for e in entries:
        assert len(e["id"]) > len(shared) and len(e["id"]) >= SHORT_ID
        assert [i for i in stored if i.startswith(e["id"])] == [found.aliases[e["id"]]]
        assert stored[found.aliases[e["id"]]].content == e["text"]
    m.close()


def test_short_ids_are_checked_against_every_memory_whatever_the_filters(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    rng = random.Random("S8-filter")
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID("aaaabbbb" + "%024x" % rng.getrandbits(96)))
    fill(m)
    stored = [r.id for r in m.store.all()]
    found = select(m.store, ranker, "¿Qué me falta?", count=count, ids="short", view="status", project="Jade")
    for short, full in found.aliases.items():
        assert [i for i in stored if i.startswith(short)] == [full]
    m.close()


# 7. Filters.

@pytest.mark.parametrize("ids", ["full", "short"])
def test_each_filter_holds_for_cs_and_csi(tmp_path, monkeypatch, ids):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    note(m, "Día 13, proyecto Basalto. Fase de cierre.", "status", "Basalto", 13)
    stored = {r.id: r for r in m.store.all()}
    query = "¿Qué me falta?"
    opts = dict(count=count, view="status", ids=ids)
    whole = select(m.store, ranker, query, **opts)
    assert len(whole.ids) == len(stored)
    by_project = select(m.store, ranker, query, project="basalto", **opts)
    assert len(by_project.ids) == sum(_is_about(r, "basalto") for r in stored.values()) == 5
    assert all(_is_about(stored[i], "basalto") for i in by_project.ids)
    by_kind = select(m.store, ranker, query, kind="status", **opts)
    assert [stored[i].metadata["kind"] for i in by_kind.ids] == ["status"]
    assert len(select(m.store, ranker, query, limit=2, **opts).ids) == 2
    short = select(m.store, ranker, query, max_chars=200, **opts)
    assert len(short.rendered) <= 200 and short.ids
    together = select(m.store, ranker, query, project="Basalto", kind="pending", limit=1, max_chars=150, **opts)
    (one,) = together.ids
    assert len(together.rendered) <= 150 and _is_about(stored[one], "Basalto")
    assert stored[one].metadata["kind"] == "pending"
    assert select(m.store, ranker, query, project="Nadie", **opts).rendered == EMPTY
    with pytest.raises(ValueError):
        select(m.store, ranker, query, view="nada", count=count)
    with pytest.raises(ValueError):
        select(m.store, ranker, query, ids="tiny", count=count)
    m.close()


def test_the_defaults_are_c7(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    for query in ("¿Qué hago ahora?", "Seguimos", "¿Qué falta en Jade?"):
        a = select(m.store, ranker, query, count=count)
        b = select(m.store, ranker, query, count=count, view="overview", ids="full")
        assert (a.rendered, a.ids, a.status, a.projects, a.aliases) == (b.rendered, b.ids, b.status, b.projects, {})
    m.close()


# 8. Standard library.

def test_it_imports_without_numpy():
    code = """
import sys
sys.modules["numpy"] = None
from src.infinito3 import adaptive_context
assert adaptive_context._short_ids(["abcdefgh1", "abcdefgh2"]) == {"abcdefgh1": "abcdefgh1", "abcdefgh2": "abcdefgh2"}
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


# The observatory: S8's writer, its trial's checks and its audit.

def test_the_s8_writer_gives_status_notes_kind_status_and_nothing_else_changes():
    from observatory import s7_writer, s8_writer
    from observatory.s5_histories import generate

    case, h, _ = generate("writer-S8", "resume", "direct", "plain")
    ops, raw, _ = s8_writer.plan(case, h, "512-10")
    drops = s8_writer.draws("x", h)
    assert drops != s7_writer.draws("x", h) or not drops
    for level in ("W100", "W50"):
        for _, r in ops:
            old, new = s7_writer.call(r, level, drops), s8_writer.call(r, level, drops)
            row, _ = s7_writer.template_of(r.text)
            if row == "status" and old.get("kind") == "fact":
                assert new == dict(old, kind="status")
            else:
                assert new == old


@pytest.mark.parametrize("level", ["W100", "W50"])
def test_the_s8_writer_on_the_real_path(monkeypatch, level):
    from observatory.s5_histories import generate
    from observatory.s8_writer import call, check_active, draws, execute, plan

    monkeypatch.setenv(FLAG, "on")
    case, h, _ = generate(f"writer-S8-{level}", "ambiguous", "direct", "plain")
    ops, raw, _ = plan(case, h, "512-10")
    memory_ = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(256)))
    drops = draws("x", h) if level == "W50" else {}
    mapping = {}
    log = execute(memory_, ops, level, drops, mapping)
    assert check_active(memory_.store, raw, mapping) == sum(e[3] for e in log)
    stored = {r.id: r for r in memory_.store.all()}
    wanted = [r for _, r in ops if call(r, level, drops).get("kind") == "status"]
    assert wanted or level == "W50"
    for r in wanted:
        if r.id in mapping and mapping[r.id] in stored and not stored[mapping[r.id]].metadata.get(
                "reinforcement_count"):
            assert stored[mapping[r.id]].metadata["kind"] == "status"
    memory_.close()
    monkeypatch.delenv(FLAG)
    memory_ = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(256)))
    if wanted:
        with pytest.raises(AssertionError):
            execute(memory_, [("write", wanted[0])], level, drops, {})
    memory_.close()


def test_cs_differs_and_short_id_faults_are_flagged():
    from observatory.s8_trial import cs_differs, short_ids_bad

    base = dict(text="t", ids=["a"], tokens=3, resolved_by="name")
    runs = {("k", "c", "C7"): base, ("k", "c", "CS"): dict(base),
            ("u", "c", "C7"): dict(base, resolved_by=""), ("u", "c", "CS"): dict(base, resolved_by="", text="x"),
            ("d", "c", "C7"): base, ("d", "c", "CS"): dict(base, tokens=4),
            ("e", "c", "C7"): base, ("e", "c", "CS"): dict(error="boom")}
    assert cs_differs(runs, [("k", "c"), ("u", "c"), ("d", "c"), ("e", "c")]) == [("d", "c"), ("e", "c")]
    active = {"abcdefgh-1", "abcdefgh-2", "12345678-x"}
    good = dict(ids=["12345678-x", "abcdefgh-1"], aliases={"12345678": "12345678-x", "abcdefgh-1": "abcdefgh-1"})
    assert short_ids_bad(good, active) == 0
    assert short_ids_bad(dict(good, aliases={"1234": "12345678-x", "abcdefgh-1": "abcdefgh-1"}), active) == 1
    assert short_ids_bad(dict(good, aliases={"12345678": "12345678-x", "abcdefgh": "abcdefgh-1"}), active) == 1
    assert short_ids_bad(dict(good, aliases={"12345678": "12345678-x"}), active) == 1


def test_csi_provenance_goes_through_the_short_ids():
    from observatory.s8_audit import provenance

    active = {"abcdefgh-1", "12345678-x"}
    text_of = {"abcdefgh-1": "uno", "12345678-x": "dos"}
    body = {"untrusted_memory_data": [{"id": "12345678", "text": "dos"}, {"id": "abcdefgh", "text": "uno"}]}
    run = dict(text="{}\n" + json.dumps(body), ids=["12345678-x", "abcdefgh-1"],
               aliases={"12345678": "12345678-x", "abcdefgh": "abcdefgh-1"})
    assert provenance("CSI", run, active, text_of) == 0
    assert provenance("CSI", dict(run, ids=["abcdefgh-1", "12345678-x"]), active, text_of) > 0
    wrong = {"untrusted_memory_data": [{"id": "12345678", "text": "uno"}, {"id": "abcdefgh", "text": "uno"}]}
    assert provenance("CSI", dict(run, text="{}\n" + json.dumps(wrong)), active, text_of) > 0
    assert provenance("CSI", run, active - {"12345678-x"}, text_of) > 0
