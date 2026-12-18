"""The adaptive context (S7 of #365): its write-time cache on the real write path and its selection.

The functional checks of docs/ADAPTIVE_CONTEXT_S7_PROTOCOL.md. A small ranker stands in for the meaning model, so
these run wherever numpy is installed; tests that need numpy or the server SDK skip without them.
"""
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

from src.infinito3 import adaptive_context
from src.infinito3.adaptive_context import EMPTY, PRETOKEN, TABLE, select
from src.infinito3.mcp_server import AgentMemory, _is_about
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore

ROOT = Path(__file__).resolve().parents[1]
FLAG = "INFINITO_ADAPTIVE_CONTEXT"


def count(text):
    """A counter with the packer's two properties: additive across its split points, and at least one per run."""
    return len(PRETOKEN.findall(text))


class Ranker:
    """Vectors from hashed words, with the model files a ranker's folder holds."""

    def __init__(self, folder: Path, size: int = 16):
        folder.mkdir(parents=True, exist_ok=True)
        for name in adaptive_context.MODEL_FILES:
            if not (folder / name).exists():
                (folder / name).write_bytes(name.encode())
        self.folder = folder
        self.size = size
        self.calls = 0

    def vector(self, text, cache=None):
        import numpy as np

        cache = OrderedDict() if cache is None else cache
        if text in cache:
            return cache[text]
        self.calls += 1
        v = np.zeros(self.size, dtype=np.float32)
        for word in re.findall(r"\w+", text.casefold()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1
        v /= np.linalg.norm(v) + 1e-9
        cache[text] = v
        return v

    def rank(self, query, texts, cache=None):
        import numpy as np

        if not texts:
            return []
        q = self.vector(query, cache)
        return [int(i) for i in np.argsort(-(np.stack([self.vector(t, cache) for t in texts]) @ q), kind="stable")]


def memory(tmp_path, monkeypatch, on=True, ranker=None, image=None):
    pytest.importorskip("numpy")
    if on:
        monkeypatch.setenv(FLAG, "on")
    else:
        monkeypatch.delenv(FLAG, raising=False)
    ranker = ranker or Ranker(tmp_path / "ranker")
    store = SQLiteCognitiveMemoryStore.from_bytes(image, HashEmbeddingProvider(64))
    return AgentMemory(store=store, ranker=ranker), ranker


def fill(m):
    """Three projects, open items, a status and an untagged memory, each dated."""
    notes = [("Día 3, proyecto Basalto. Falta: preparar la demo, serie aa01.", "pending", "Basalto", "2026-01-04"),
             ("Día 5, proyecto Basalto. Fase de ejecución.", "fact", "Basalto", "2026-01-06"),
             ("Día 6, proyecto Jade. Objetivo: lijar la mesa, serie bb02.", "pending", "Jade", "2026-01-07"),
             ("Día 8, proyecto Jade. Anulada: lijar la mesa, serie bb02.", "decision", "Jade", "2026-01-09"),
             ("Día 9, proyecto Rubí. Ahora: pulir el suelo, serie cc03.", "pending", "Rubí", "2026-01-10"),
             ("Rubí: llegó la factura dd04; sin cambios.", "fact", "Rubí", "2026-01-11"),
             ("Día 10, proyecto Basalto. Compromiso: grabar el vídeo, serie ee05.", "pending", "Basalto",
              "2026-01-11"),
             ("Día 12, proyecto Jade. Previsto: medir el consumo, serie ff06.", "to_verify", "Jade", "2026-01-13"),
             ("Día 4, proyecto Basalto. Hay que hacer: afilar las cuchillas, serie gg07.", None, None, "2026-01-05")]
    for text, kind, project, date in notes:
        assert m.remember(text, kind=kind, project=project, date=date).startswith("Remembered")
    assert m.remember("Me gustan las respuestas cortas.").startswith("Remembered")
    return {r.content: r.id for r in m.store.all()}


def rows(m):
    return {row[0]: tuple(row[1:]) for row in m.store._conn.execute(
        f"SELECT memory_id, model, content_sha256, vector FROM {TABLE}")}


def tables(store):
    return sorted(row[0] for row in store._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))


def items(selection):
    return json.loads(selection.rendered.split("\n", 1)[1] if "\n" in selection.rendered
                      else selection.rendered)["untrusted_memory_data"]


# 1. Flag off.

def test_with_the_flag_off_nothing_is_attached_created_or_run(tmp_path, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("cache code ran with the flag off")

    monkeypatch.setattr(adaptive_context, "attach", refuse)
    monkeypatch.setattr(adaptive_context.CacheWriter, "__call__", refuse)
    m, ranker = memory(tmp_path, monkeypatch, on=False)
    assert m.store.on_insert is None
    ids = fill(m)
    assert ranker.calls == 0  # no vector was worked out on any write
    assert m.recall("Basalto", limit=3).startswith("Memories about the user")  # recall ranks as it always has
    assert m.forget([ids["Me gustan las respuestas cortas."]]).startswith("Deleted 1")
    assert tables(m.store) == ["forget_log", "memories"]


def test_other_values_of_the_flag_are_off(tmp_path, monkeypatch):
    for value in ("", "off", "1", "true", "yes"):
        monkeypatch.setenv(FLAG, value)
        store = SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64))
        assert AgentMemory(store=store, ranker=Ranker(tmp_path / "r")).store.on_insert is None
    monkeypatch.setenv(FLAG, " ON ")
    pytest.importorskip("numpy")
    store = SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64))
    assert AgentMemory(store=store, ranker=Ranker(tmp_path / "r")).store.on_insert is not None


def test_with_the_flag_on_and_no_ranker_nothing_changes(tmp_path, monkeypatch):
    monkeypatch.setenv(FLAG, "on")
    m = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)))
    fill(m)
    assert m.store.on_insert is None and tables(m.store) == ["forget_log", "memories"]


# The write path with the flag on.

def test_each_new_memory_gets_its_row_and_a_repeat_keeps_it(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    m, ranker = memory(tmp_path, monkeypatch)
    ids = fill(m)
    found = rows(m)
    assert set(found) == set(ids.values())
    model = adaptive_context.fingerprint(ranker.folder)
    for content, memory_id in ids.items():
        kept_model, digest, blob = found[memory_id]
        assert kept_model == model and digest == hashlib.sha256(content.encode()).hexdigest()
        assert blob == ranker.vector(content, OrderedDict()).tobytes()
        assert np.frombuffer(blob, dtype=np.float32).shape == (ranker.size,)
    again = m.remember("Día 5, proyecto Basalto. Fase de ejecución.", kind="fact", project="Basalto",
                       date="2026-01-06")
    assert again.split()[2].rstrip(".") == ids["Día 5, proyecto Basalto. Fase de ejecución."]
    assert rows(m) == found
    assert m.store.on_insert.last_ms >= 0


def test_the_fingerprint_follows_the_model_files(tmp_path):
    a, b = Ranker(tmp_path / "a"), Ranker(tmp_path / "b")
    assert adaptive_context.fingerprint(a.folder) == adaptive_context.fingerprint(b.folder)
    (tmp_path / "c").mkdir()
    for name in adaptive_context.MODEL_FILES:
        (tmp_path / "c" / name).write_bytes(name.encode() + b"!")
    assert adaptive_context.fingerprint(tmp_path / "c") != adaptive_context.fingerprint(a.folder)


# 2. Transaction.

def test_a_failure_after_the_row_keeps_neither_the_row_nor_the_memory(tmp_path, monkeypatch):
    m, _ = memory(tmp_path, monkeypatch)
    fill(m)
    before = (len(m.store.all()), len(rows(m)))
    writer = m.store.on_insert

    def broken(connection, record):
        writer(connection, record)
        assert connection.execute(f"SELECT 1 FROM {TABLE} WHERE memory_id = ?", (record.id,)).fetchone()
        raise RuntimeError("injected")

    m.store.on_insert = broken
    with pytest.raises(RuntimeError, match="injected"):
        m.remember("Día 20, proyecto Jade. Falta: vaciar el depósito, serie hh08.", kind="pending",
                   project="Jade", date="2026-01-21")
    assert (len(m.store.all()), len(rows(m))) == before
    assert not any("vaciar el depósito" in r.content for r in m.store.all(include_inactive=True))


def test_a_failure_on_the_first_row_leaves_no_table(tmp_path, monkeypatch):
    m, _ = memory(tmp_path, monkeypatch)
    writer = m.store.on_insert

    def broken(connection, record):
        writer(connection, record)
        raise RuntimeError("injected")

    m.store.on_insert = broken
    with pytest.raises(RuntimeError):
        m.remember("Día 1, proyecto Jade. Falta: vaciar el depósito, serie hh08.", kind="pending", project="Jade")
    assert m.store.all() == [] and tables(m.store) == ["forget_log", "memories"]


# 3. Purge.

@pytest.mark.parametrize("on", [True, False])
def test_forget_deletes_the_row_and_the_image_keeps_no_vector(tmp_path, monkeypatch, on):
    m, ranker = memory(tmp_path, monkeypatch)
    ids = fill(m)
    text = "Día 9, proyecto Rubí. Ahora: pulir el suelo, serie cc03."
    blob = rows(m)[ids[text]][2]
    if not on:
        m, _ = memory(tmp_path, monkeypatch, on=False, ranker=ranker, image=m.store.to_bytes())
        assert m.store.on_insert is None
    assert m.forget([ids[text]]).startswith("Deleted 1")
    assert ids[text] not in rows(m) and len(rows(m)) == len(ids) - 1
    image = m.store.to_bytes()
    assert blob not in image and text.encode() not in image


def test_a_purge_that_fails_on_the_row_keeps_the_memory(tmp_path, monkeypatch):
    import sqlite3

    m, _ = memory(tmp_path, monkeypatch)
    ids = fill(m)
    with m.store._conn:
        m.store._conn.execute(f"CREATE TRIGGER keep BEFORE DELETE ON {TABLE} BEGIN SELECT RAISE(ABORT, 'no'); END")
    memory_id = ids["Día 6, proyecto Jade. Objetivo: lijar la mesa, serie bb02."]
    with pytest.raises(sqlite3.DatabaseError):
        m.store.purge([memory_id])
    assert memory_id in {r.id for r in m.store.all()} and memory_id in rows(m)


@pytest.mark.parametrize("on", [True, False])
def test_a_correction_replaces_the_row(tmp_path, monkeypatch, on):
    from src.infinito3.remote_memory import _correct

    m, ranker = memory(tmp_path, monkeypatch)
    ids = fill(m)
    old = "Día 3, proyecto Basalto. Falta: preparar la demo, serie aa01."
    if not on:
        m, _ = memory(tmp_path, monkeypatch, on=False, ranker=ranker, image=m.store.to_bytes())
    new = "Día 3, proyecto Basalto. Falta: preparar la demo final, serie aa01."
    assert _correct(m, ids[old], new) == "corrected"
    current = {r.content: r.id for r in m.store.all()}
    assert old not in current and ids[old] not in rows(m)
    assert (current[new] in rows(m)) is on
    assert rows(m).keys() <= set(current.values())


# 4. Fallback.

def test_rows_that_do_not_match_are_not_used(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    # Untagged memories only: no project and no status record, so the order is by meaning alone.
    for text in ("La bomba del pozo pierde agua.", "El tejado necesita tejas nuevas.",
                 "La impresora no tiene tóner.", "El coche pasa la revisión en marzo.",
                 "La puerta del garaje chirría.", "El jardín necesita abono."):
        assert m.remember(text, kind="fact", date="2026-02-01").startswith("Remembered")
    ids = {r.content: r.id for r in m.store.all()}
    query = "¿Qué le pasa a la bomba del pozo?"
    expected = select(m.store, ranker, query, count=count, limit=1, use_cache=False)
    cached = select(m.store, ranker, query, count=count, limit=1)
    assert (cached.rendered, cached.tokens, cached.ids) == (expected.rendered, expected.tokens, expected.ids)
    assert expected.ids == (ids["La bomba del pozo pierde agua."],)
    # A memory left out of the packet, given the query's own vector: used, it would be picked first.
    content = "El jardín necesita abono."
    outside = ids[content]
    planted = ranker.vector(query, OrderedDict()).tobytes()
    model = adaptive_context.fingerprint(ranker.folder)
    digest = hashlib.sha256(content.encode()).hexdigest()

    def plant(model_, digest_):
        with m.store._conn:
            m.store._conn.execute(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?, ?, ?)",
                                  (outside, model_, digest_, planted))

    plant(model, digest)
    assert select(m.store, ranker, query, count=count, limit=1).ids == (outside,)  # a used row shows
    for model_, digest_ in ((model[::-1], digest), (model, digest[::-1])):
        plant(model_, digest_)
        found = select(m.store, ranker, query, count=count, limit=1)
        assert (found.rendered, found.ids, found.tokens) == (expected.rendered, expected.ids, expected.tokens)
    with m.store._conn:
        m.store._conn.execute(f"DELETE FROM {TABLE} WHERE memory_id = ?", (outside,))
    found = select(m.store, ranker, query, count=count, limit=1)
    assert (found.rendered, found.ids) == (expected.rendered, expected.ids)


def test_reads_never_write_and_backfill_fills_what_is_missing(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch, on=False)
    fill(m)
    assert tables(m.store) == ["forget_log", "memories"]
    before = select(m.store, ranker, "Seguimos", count=count)
    assert tables(m.store) == ["forget_log", "memories"]
    spent = adaptive_context.backfill(m.store, ranker)
    assert len(spent) == len(m.store.all()) == len(rows(m))
    assert adaptive_context.backfill(m.store, ranker) == []
    with m.store._conn:
        m.store._conn.execute(f"UPDATE {TABLE} SET model = 'other' WHERE rowid = 1")
    assert len(adaptive_context.backfill(m.store, ranker)) == 1
    after = select(m.store, ranker, "Seguimos", count=count)
    assert (after.rendered, after.ids) == (before.rendered, before.ids)


# The selection.

def test_with_the_cache_the_query_is_the_only_vector_worked_out(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    calls = ranker.calls
    found = select(m.store, ranker, "¿Por dónde sigo con Jade?", count=count)
    assert ranker.calls == calls + 1
    full = select(m.store, ranker, "¿Por dónde sigo con Jade?", count=count, use_cache=False)
    assert ranker.calls == calls + 2 + len(m.store.all())
    assert (found.rendered, found.ids, found.tokens) == (full.rendered, full.ids, full.tokens)
    assert set(found.split) == {"read_ms", "model_ms", "rest_ms"}


def test_a_named_project_comes_first_by_meaning_and_recency(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    ids = fill(m)
    jade = {i for c, i in ids.items() if "Jade" in c}
    found = select(m.store, ranker, "¿Qué me falta por hacer en Jade?", count=count, limit=len(jade))
    assert found.projects == ("Jade",) and found.status == () and set(found.ids) == jade


def test_resume_takes_the_most_recently_active_project(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    assert select(m.store, ranker, "Seguimos", count=count).projects == ("Jade",)
    assert select(m.store, ranker, "¿Qué hago ahora?", count=count).projects == ()


def test_without_a_project_what_overview_shows_comes_first(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    ids = fill(m)
    found = select(m.store, ranker, "¿Qué hago ahora?", count=count)
    expected = [  # Jade (day 13), then Rubí and Basalto (day 11, Basalto written later), newest first
        "Día 12, proyecto Jade. Previsto: medir el consumo, serie ff06.",
        "Día 6, proyecto Jade. Objetivo: lijar la mesa, serie bb02.",
        "Día 10, proyecto Basalto. Compromiso: grabar el vídeo, serie ee05.",
        "Día 3, proyecto Basalto. Falta: preparar la demo, serie aa01.",
        "Rubí: llegó la factura dd04; sin cambios.",
        "Día 9, proyecto Rubí. Ahora: pulir el suelo, serie cc03."]
    assert found.status == tuple(ids[c] for c in expected)
    untagged = ids["Día 4, proyecto Basalto. Hay que hacer: afilar las cuchillas, serie gg07."]
    assert untagged not in found.status


def test_packets_are_oldest_first_and_counted_in_full(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    prefix = '{"query":"¿Qué hago ahora?"}\n'
    for budget in (40, 80, 200, 2000):
        found = select(m.store, ranker, "¿Qué hago ahora?", count=count, budget=budget, prefix=prefix)
        assert found.tokens == count(found.rendered) <= budget and found.rendered.startswith(prefix)
        said = {r.id: r.metadata.get("said_at", "")[:10] for r in m.store.all()}
        days = [said[i] or "9999" for i in found.ids]
        assert days == sorted(days)
    with pytest.raises(ValueError, match="budget"):
        select(m.store, ranker, "x", count=count, budget=3, prefix=prefix)


# 5. Filters.

def test_each_filter_holds_alone_and_together(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    stored = {r.id: r for r in m.store.all()}
    query = "¿Qué me falta?"
    whole = select(m.store, ranker, query, count=count)
    assert len(whole.ids) == len(stored)
    by_project = select(m.store, ranker, query, count=count, project="basalto")
    assert by_project.ids and all(_is_about(stored[i], "basalto") for i in by_project.ids)
    assert len(by_project.ids) == sum(_is_about(r, "basalto") for r in stored.values()) == 4
    by_kind = select(m.store, ranker, query, count=count, kind="pending")
    assert by_kind.ids and all(stored[i].metadata.get("kind") == "pending" for i in by_kind.ids)
    assert len(select(m.store, ranker, query, count=count, limit=2).ids) == 2
    short = select(m.store, ranker, query, count=count, max_chars=200)
    assert len(short.rendered) <= 200 and short.ids
    together = select(m.store, ranker, query, count=count, project="Basalto", kind="pending", limit=1,
                      max_chars=150)
    assert len(together.ids) == 1 and len(together.rendered) <= 150
    (one,) = together.ids
    assert _is_about(stored[one], "Basalto") and stored[one].metadata["kind"] == "pending"
    assert select(m.store, ranker, query, count=count, project="Nadie").rendered == EMPTY
    with pytest.raises(ValueError):
        select(m.store, ranker, query, count=count, max_chars=10)


# 6. Account identity.

def test_two_accounts_never_see_each_other(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from src.infinito3.remote import People, SealedMemories

    pytest.importorskip("numpy")
    monkeypatch.setenv(FLAG, "on")
    ranker = Ranker(tmp_path / "ranker")
    people = People(tmp_path / "people")
    keys = {name: people.key(name, people.add(name)) for name in ("ana", "luis")}
    sealed = SealedMemories(people, ranker=ranker)
    written = {}
    for name in keys:
        written[name] = sealed.use(name, keys[name], lambda m: fill(m), writes=True)
    assert set(written["ana"]) == set(written["luis"])  # the same words in both
    for name, other in (("ana", "luis"), ("luis", "ana")):
        found = sealed.use(name, keys[name], lambda m: select(m.store, m.ranker, "¿Qué hago ahora?", count=count),
                           writes=False)
        assert set(found.ids) <= set(written[name].values())
        assert not set(found.ids) & set(written[other].values())


def test_teams_spaces_and_the_vault_are_never_read(tmp_path, monkeypatch):
    source = (ROOT / "src" / "infinito3" / "adaptive_context.py").read_text(encoding="utf-8")
    assert not re.search(r"remote_teams|vault|remote_shares", source)
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    before = set(sys.modules)
    select(m.store, ranker, "Seguimos", count=count)
    assert not {n for n in set(sys.modules) - before if re.search(r"teams|vault|shares", n)}


# 7. Permissions.

def test_the_flag_adds_no_tool_and_no_refusal_changes(tmp_path, monkeypatch):
    pytest.importorskip("mcp.server.mcpserver")
    anyio = pytest.importorskip("anyio")
    pytest.importorskip("httpx2")
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("cryptography")
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from src.infinito3 import remote_apps
    from src.infinito3.mcp_server import TOOL_DESCRIPTIONS
    from src.infinito3.remote import People, build_app

    def served(flag):
        monkeypatch.setenv(FLAG, flag)
        people = People(tmp_path / flag)
        token = people.add("ana")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(build_app(people), host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.05)

        async def call():
            async with streamable_http_client(f"http://127.0.0.1:{port}/u/{token}/mcp") as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    tools = sorted((t.name, t.description) for t in (await client.list_tools()).tools)
                    await client.call_tool("remember", {"statement": "Día 1, proyecto Jade. Falta: lijar la mesa.",
                                                        "kind": "pending", "project": "Jade",
                                                        "date": "2026-01-02"})
                    answer = (await client.call_tool("recall", {"query": "Jade"})).content[0].text
                    return tools, re.sub(r"\[[0-9a-f-]{36}\]", "[id]", answer)

        try:
            return anyio.run(call)
        finally:
            server.should_exit = True
            thread.join(timeout=10)

    assert served("on") == served("off")
    for flag in ("on", "off"):
        monkeypatch.setenv(FLAG, flag)
        answers = {(level, tool): remote_apps.refusal(level, tool, "https://x.example")
                   for level in remote_apps.LEVELS for tool in TOOL_DESCRIPTIONS}
        if flag == "on":
            refusals = answers
        else:
            assert answers == refusals


# 8. Provenance.

def test_every_id_is_an_active_memory_with_its_own_words(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    ids = fill(m)
    m.forget([ids["Día 3, proyecto Basalto. Falta: preparar la demo, serie aa01."]])
    stored = {r.id: r.content for r in m.store.all()}
    for query in ("Seguimos", "¿Qué hago ahora?", "¿Qué me falta en Basalto?", "lijar"):
        found = select(m.store, ranker, query, count=count, prefix="{}\n")
        entries = items(found)
        assert [e["id"] for e in entries] == list(found.ids)
        assert all(stored[e["id"]] == e["text"] for e in entries)


# 9. Standard library.

def test_it_imports_and_stays_out_of_the_way_without_numpy(tmp_path):
    code = """
import sys
sys.modules["numpy"] = None
from pathlib import Path
from src.infinito3 import adaptive_context
from src.infinito3.mcp_server import AgentMemory
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore

class Ranker:
    folder = Path(sys.argv[1])
    def vector(self, text, cache=None):
        raise AssertionError("no vector without numpy")
    def rank(self, query, texts, cache=None):
        return list(range(len(texts)))

for name in adaptive_context.MODEL_FILES:
    (Ranker.folder / name).write_bytes(b"x")
assert not adaptive_context.usable(Ranker())
m = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)), ranker=Ranker())
assert m.store.on_insert is None
assert m.remember("Día 1, proyecto Jade. Falta: lijar la mesa.", kind="pending", project="Jade").startswith("Remembered")
assert "lijar la mesa" in m.recall("Jade")
try:
    adaptive_context.select(m.store, Ranker(), "Jade", count=len)
except RuntimeError:
    pass
else:
    raise AssertionError("select without numpy")
names = [r[0] for r in m.store._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
assert sorted(names) == ["forget_log", "memories"], names
print("ok")
"""
    folder = tmp_path / "ranker"
    folder.mkdir()
    env = dict(os.environ, INFINITO_ADAPTIVE_CONTEXT="on", PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-c", code, str(folder)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120)
    assert done.stdout.strip() == "ok", done.stderr
