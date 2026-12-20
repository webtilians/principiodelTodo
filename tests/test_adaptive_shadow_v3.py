"""S10, phase 3 of #365: C8 in shadow beside the hook (docs/ADAPTIVE_CONTEXT_S10_PROTOCOL.md).

The checks the protocol locks before data: off by default and inert for every account not named; the hook's answers
unchanged in period 1; period 2's texts word for word, for the named account only; the arms as specified; nothing kept
that the secret filter refuses or that a forget deletes; the review blind until every packet is rated. A small ranker
stands in for the meaning model; tests that need numpy, cryptography or the server SDK skip without them.
"""
import asyncio
import inspect
import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.infinito3 import adaptive_context
from src.infinito3 import adaptive_shadow as shadow
from src.infinito3 import remote_client
from src.infinito3.mcp_server import INSTRUCTIONS, KINDS, TOOL_DESCRIPTIONS, AgentMemory
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from tests.test_adaptive_context_v3 import Ranker

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "ADAPTIVE_CONTEXT_S10_PROTOCOL.md"
PASSWORD = "mi casa tiene un limonero"
NOTES = [("Día 3, proyecto Basalto. Falta: preparar la demo, serie aa01.", "pending", "Basalto", "2026-01-04"),
         ("Día 5, proyecto Basalto. Fase de ejecución.", "status", "Basalto", "2026-01-06"),
         ("Día 6, proyecto Jade. Objetivo: lijar la mesa, serie bb02.", "pending", "Jade", "2026-01-07"),
         ("Día 8, proyecto Jade. Anulada: lijar la mesa, serie bb02.", "decision", "Jade", "2026-01-09"),
         ("Día 9, proyecto Rubí. Ahora: pulir el suelo, serie cc03.", "pending", "Rubí", "2026-01-10"),
         ("Rubí: llegó la factura dd04; sin cambios.", "fact", "Rubí", "2026-01-11"),
         ("Día 10, proyecto Basalto. Compromiso: grabar el vídeo, serie ee05.", "pending", "Basalto", "2026-01-11"),
         ("Día 12, proyecto Jade. Previsto: medir el consumo, serie ff06.", "to_verify", "Jade", "2026-01-13"),
         ("Día 4, proyecto Basalto. Hay que hacer: afilar las cuchillas, serie gg07.", None, None, "2026-01-05"),
         ("Me gustan las respuestas cortas.", None, None, None)]
QUERY = "¿Qué falta por hacer en el proyecto Basalto?"
SMALL = 420  # a room where C8 and R must leave memories out, so the three sets differ


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for name in (shadow.FLAG, shadow.ACCOUNTS, shadow.PERIOD, "INFINITO_ADAPTIVE_CONTEXT", "INFINITO_MAM_BETA1"):
        monkeypatch.delenv(name, raising=False)
    shadow._RECENT.clear()
    shadow._LAST_WRITE.clear()
    yield
    shadow._RECENT.clear()
    shadow._LAST_WRITE.clear()


def opt_in(monkeypatch, period="1", accounts="ana"):
    monkeypatch.setenv(shadow.FLAG, "on")
    monkeypatch.setenv(shadow.ACCOUNTS, accounts)
    monkeypatch.setenv(shadow.PERIOD, period)


def hidden(**fields):
    return "".join(f'<input type="hidden" name="{k}" value="{v}">' for k, v in fields.items())


def quoted(text):
    """The protocol's quote blocks, each as one line."""
    blocks, current = [], []
    for line in text.splitlines() + [""]:
        if line.startswith(">"):
            current.append(line[1:].strip())
        elif current:
            blocks.append(" ".join(current))
            current = []
    return blocks


# 1. Off by default; on only for the named account.

def test_off_by_default_and_for_every_account_not_named(tmp_path, monkeypatch):
    assert not shadow.enabled() and not shadow.opted_in("ana") and shadow.period() is None
    assert shadow.accepted_kinds("ana") is None and shadow.open_for(tmp_path, b"k" * 32, "ana", None) is None
    assert shadow.instructions_for("ana", INSTRUCTIONS) == INSTRUCTIONS
    opt_in(monkeypatch, "2", " Ana , luis ")
    assert shadow.opted_in("ana") and shadow.opted_in("LUIS") and not shadow.opted_in("vera")
    assert not shadow.opted_in(None) and shadow.open_for(tmp_path, b"k" * 32, "vera", None) is None
    assert shadow.accepted_kinds("vera") is None and shadow.instructions_for("vera", INSTRUCTIONS) == INSTRUCTIONS
    assert shadow.accepted_kinds("ana") == KINDS + ("status",)
    monkeypatch.setenv(shadow.PERIOD, "1")
    assert shadow.accepted_kinds("ana") is None and shadow.instructions_for("ana", INSTRUCTIONS) == INSTRUCTIONS
    monkeypatch.setenv(shadow.PERIOD, "review")
    assert shadow.period() is None and shadow.accepted_kinds("ana") is None and shadow.opted_in("ana")
    monkeypatch.setenv(shadow.FLAG, "off")
    assert not shadow.opted_in("ana") and shadow.open_for(tmp_path, b"k" * 32, "ana", None) is None


def test_with_the_flag_off_the_server_never_loads_the_module(tmp_path):
    code = (
        "import json, os, site, sys\n"
        "for path in json.loads(sys.argv[1]):\n"
        "    site.addsitedir(path) if path.endswith('site-packages') else None\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "os.environ.pop('INFINITO_ADAPTIVE_SHADOW', None)\n"
        "try:\n"
        "    import mcp.server.mcpserver, cryptography\n"
        "except ImportError:\n"
        "    print('skip'); raise SystemExit\n"
        "from src.infinito3.remote import People, build_app\n"
        "import src.infinito3.remote_memory\n"
        "build_app(People(sys.argv[3]), 'http://127.0.0.1:9')\n"
        "print('loaded' if 'src.infinito3.adaptive_shadow' in sys.modules else 'not loaded')\n")
    done = subprocess.run([sys.executable, "-c", code, json.dumps(sys.path), str(ROOT), str(tmp_path)],
                          capture_output=True, text=True, timeout=120)
    if done.stdout.strip() == "skip":
        pytest.skip("the server SDK is not installed")
    assert done.stdout.strip() == "not loaded", done.stderr


def test_it_imports_without_numpy():
    code = "import sys; sys.modules['numpy'] = None; import src.infinito3.adaptive_shadow; print('ok')"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert done.stdout.strip() == "ok", done.stderr


# 2. Period 2's texts, word for word, and status only where asked.

def test_period_2_texts_are_the_protocols_word_for_word():
    blocks = quoted(PROTOCOL.read_text(encoding="utf-8"))
    assert shadow.TEXTS["remember"] in blocks and shadow.TEXTS["remember_many"] in blocks
    assert shadow.INSTRUCTION_LINE in blocks
    assert INSTRUCTIONS.count(shadow.MASTER_LINE) == 1
    changed = shadow.INSTRUCTION_LINE.join(INSTRUCTIONS.split(shadow.MASTER_LINE))
    assert changed.count(shadow.INSTRUCTION_LINE) == 1 and shadow.MASTER_LINE not in changed
    assert set(shadow.TEXTS) <= set(TOOL_DESCRIPTIONS)


def test_status_is_accepted_only_by_a_memory_told_so():
    plain = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)))
    said = plain.remember("Acme está en fase de pruebas.", kind="status", project="Acme")
    assert said == f"Not stored: kind must be one of {', '.join(KINDS)}."
    told = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)),
                       accepted_kinds=KINDS + ("status",))
    assert told.remember("Acme está en fase de pruebas.", kind="status", project="Acme").startswith("Remembered")
    assert "status" in told.remember("Acme va bien.", kind="estado", project="Acme")
    assert told.store.all()[0].metadata["kind"] == "status"


def test_the_middleware_changes_only_an_opted_in_accounts_texts_in_period_2(monkeypatch):
    tools = [{"name": name, "description": TOOL_DESCRIPTIONS[name]} for name in ("remember", "remember_many", "recall")]

    def run(method, person, memories="accounts"):
        answer = {"instructions": INSTRUCTIONS} if method == "initialize" else {"tools": tools}
        ctx = SimpleNamespace(method=method, request=SimpleNamespace(
            scope={"state": {"infinito_person": person, "infinito_memories": memories}}))

        async def call_next(_ctx):
            return answer

        return asyncio.run(shadow.TextsFor()(ctx, call_next)), answer

    opt_in(monkeypatch, "2")
    told, _ = run("initialize", "ana")
    assert shadow.INSTRUCTION_LINE in told["instructions"] and shadow.MASTER_LINE not in told["instructions"]
    listed, _ = run("tools/list", "ana")
    assert [t["description"] for t in listed["tools"]] == [shadow.TEXTS["remember"], shadow.TEXTS["remember_many"],
                                                           TOOL_DESCRIPTIONS["recall"]]
    for method, person, memories in (("initialize", "vera", "accounts"), ("tools/list", "vera", "accounts"),
                                     ("initialize", "ana", "people"), ("tools/call", "ana", "accounts")):
        out, given = run(method, person, memories)
        assert out is given
    monkeypatch.setenv(shadow.PERIOD, "1")
    for method in ("initialize", "tools/list"):
        out, given = run(method, "ana")
        assert out is given


# 3. Which calls are the hook's.

def test_only_the_hooks_two_calls_are_shadowed():
    app = "INFINITO on portatil"
    assert shadow.hook_call(app, QUERY, 20, None, None, None) == "message"
    assert shadow.hook_call(app, "pending work", 15, None, "pending", None) == "pending"
    desktop = re.search(r'NAME = "([^"]+)"', (ROOT / "desktop" / "infinito_desktop" / "__init__.py").read_text(
        encoding="utf-8")).group(1)
    assert 'f"{NAME} en {socket.gethostname()}"' in (ROOT / "desktop" / "infinito_desktop" / "server.py").read_text(
        encoding="utf-8")
    for args in ((f"{desktop} en portatil", QUERY, 20, None, None, None), ("Prueba", QUERY, 20, None, None, None),
                 ("ChatGPT", QUERY, 20, None, None, None), (None, QUERY, 20, None, None, None),
                 (app, QUERY, None, None, None, None), (app, QUERY, 10, None, None, None),
                 (app, QUERY, 20, "Basalto", None, None), (app, QUERY, 20, None, "fact", None),
                 (app, QUERY, 20, None, None, 4000), (app, "", 20, None, None, None),
                 (app, "otra cosa", 15, None, "pending", None), (app, "pending work", 20, None, "pending", None),
                 (app, "pending work", 15, "Basalto", "pending", None)):
        assert shadow.hook_call(*args) is None, args
    # The hook's own sign-in and calls, read from its code.
    assert 'client_name=f"INFINITO on {socket.gethostname()}"' in inspect.getsource(remote_client.login)
    assert 'recall("pending work", limit=HOOK_PENDING, kind="pending")' in inspect.getsource(remote_client)


def test_the_room_is_what_the_hook_leaves_after_the_guidelines():
    assert shadow.room("") == remote_client.HOOK_CHARS
    assert shadow.room("x" * 100) == remote_client.HOOK_CHARS - 102


# 4. The shadow on the real SealedMemories.

@pytest.fixture
def account(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cryptography")
    from src.infinito3.remote import People, SealedMemories
    from src.infinito3.remote_accounts import Accounts

    opt_in(monkeypatch)
    accounts = Accounts(People(tmp_path / "people").folder)
    key, _ = accounts.create("ana", PASSWORD)
    ranker = Ranker(tmp_path / "ranker")
    sealed = SealedMemories(accounts, ranker, adaptive=True)

    def fill(memory):
        for text, kind, project, date in NOTES:
            said = memory.remember(text, kind=kind if kind != "status" else "fact", project=project, date=date)
            assert said.startswith("Remembered"), said
        return "ok"

    sealed.use("ana", key, fill, writes=True)
    return SimpleNamespace(sealed=sealed, key=key, ranker=ranker, folder=accounts.memory_folder("ana"),
                           use=lambda action, writes=False: sealed.use("ana", key, action, writes=writes))


def data_of(account):
    return shadow.Trial(account.folder, account.key, "ana", account.ranker).data()


def message(account, query=QUERY, room=SMALL, client="c1"):
    call = shadow.Call("message", query, client, room)
    return account.use(lambda m: m.adaptive.observe(m, call, lambda: m.recall(query, 20)))


def pending(account, client="c1"):
    call = shadow.Call("pending", "pending work", client, shadow.room(""))
    return account.use(lambda m: m.adaptive.observe(m, call, lambda: m.recall("pending work", 15, None, "pending")))


def row_of(per, k=-1):
    return dict(zip(shadow.ROW, per["rows"][k]))


def test_the_answer_is_unchanged_and_the_arms_are_the_protocols(account, monkeypatch):
    answer = message(account)
    plain = account.use(lambda m: m.recall(QUERY, 20))
    assert answer == plain
    per = data_of(account)["periods"]["1"]
    row, entry = row_of(per), per["entries"][0]

    def expected(m):
        found = m.store.all()
        chosen = adaptive_context.select(m.store, account.ranker, QUERY, count=len, budget=SMALL,
                                         prefix=shadow.PREFIX, view="status", ids="short")
        # R by hand: cosine to the query, ties by id, packed by C8's packer, oldest first.
        short = adaptive_context._short_ids([r.id for r in found])
        written = {r.id: i for i, r in enumerate(found)}
        ordered = sorted(found, key=lambda r: (shadow._day(r), written[r.id], r.id))
        asked = account.ranker.vector(QUERY)
        scores = [float(account.ranker.vector(r.content) @ asked) for r in ordered]
        order = sorted(range(len(ordered)), key=lambda i: (-scores[i], ordered[i].id))
        shown = [(short[r.id], r.content) for r in ordered]
        packed = adaptive_context._pack(shown, order, len, SMALL - len(shadow.PREFIX))
        return ([r.id for r in found if r.id in set(shadow._answer_ids(plain))], list(chosen.ids),
                [ordered[i].id for i in sorted(packed)], chosen)

    m_ids, c8_ids, r_ids, chosen = account.use(expected)
    assert entry["arms"] == {"M": shadow._answer_ids(plain), "C8": c8_ids, "R": r_ids}
    assert set(entry["arms"]["M"]) == set(m_ids) and len(m_ids) == len(NOTES)  # recall shows every memory up to 150
    assert 0 < len(c8_ids) < len(NOTES) and 0 < len(r_ids) < len(NOTES)
    assert (row["m"], row["c8"], row["r"]) == (len(NOTES), len(c8_ids), len(r_ids))
    assert row["c8_chars"] == chosen.tokens <= SMALL and row["r_chars"] <= SMALL
    assert row["c8m"] == len(set(c8_ids) & set(m_ids)) and row["c8r"] == len(set(c8_ids) & set(r_ids))
    assert row["equal"] == 0 and row["first"] == 0 and row["resolved"] == chosen.resolved_by
    assert row["hits"] == len(NOTES) and row["misses"] == 0  # every write was cached for this account
    assert entry["query"] == QUERY and set(entry) == {"uid", "t", "query", "arms", "resolved", "first"}
    assert per["counts"]["message"] == 1 and per["counts"]["eligible"] == 1 and len(per["cache_ms"]) == len(NOTES)


def test_a_pending_call_joins_the_message_call_of_the_same_app_within_seconds(account, monkeypatch):
    message(account)
    answer = pending(account)
    added = shadow._answer_ids(answer)
    assert added
    per = data_of(account)["periods"]["1"]
    assert row_of(per)["first"] == 1 and per["entries"][0]["first"] is True
    assert set(added) <= set(per["entries"][0]["arms"]["M"])
    assert per["counts"]["pending"] == 1 and per["counts"]["joined"] == 1
    message(account, "¿Y Jade?", client="c1")
    pending(account, client="c2")  # another app's: no join
    clock = time.monotonic() + shadow.JOIN_SECONDS + 1
    message(account, "¿Y Rubí?", client="c3")
    monkeypatch.setattr(shadow.time, "monotonic", lambda: clock)
    pending(account, client="c3")  # too late
    per = data_of(account)["periods"]["1"]
    assert per["counts"]["pending"] == 3 and per["counts"]["joined"] == 1
    assert [row_of(per, k)["first"] for k in range(3)] == [1, 0, 0]


def test_a_query_the_filter_refuses_is_never_kept(account):
    secret = "Mi pin es 4821, ¿qué falta en Basalto?"
    answer = message(account, secret)
    assert answer == account.use(lambda m: m.recall(secret, 20))
    per = data_of(account)["periods"]["1"]
    assert per["counts"]["refused_queries"] == 1 and per["entries"] == [] and per["counts"]["message"] == 1
    raw = (account.folder / shadow.FILE).read_bytes()
    assert raw.startswith(shadow.MAGIC) and b"4821" not in raw and "4821" not in json.dumps(data_of(account))


def test_forgetting_a_memory_drops_every_entry_that_lists_it_before_forget_answers(account):
    message(account)
    message(account, "¿Qué hay de Jade?")
    per = data_of(account)["periods"]["1"]
    assert len(per["entries"]) == 2
    gone = per["entries"][0]["arms"]["C8"][0]
    listing = sum(gone in {i for arm in shadow.ARMS for i in e["arms"][arm]} for e in per["entries"])
    said = account.use(lambda m: m.forget([gone]), writes=True)
    assert said.startswith("Deleted 1 memories")
    per = data_of(account)["periods"]["1"]
    assert all(gone not in e["arms"][arm] for e in per["entries"] for arm in shadow.ARMS)
    assert per["counts"]["dropped_forget"] == listing


def test_a_forget_still_reaches_the_listener_before_and_a_failed_write_removes_the_file(account, monkeypatch):
    message(account)
    heard = []

    def forget_with_a_listener(m):
        m.store.on_purge = lambda ids: heard.append(list(ids))  # MAM-BETA-1's slot, set before the trial's
        m.adaptive.attach(m)
        return m.forget([m.store.all()[0].id])

    def refuse(_self):
        raise OSError("disk full")

    monkeypatch.setattr(shadow.Trial, "_write", refuse)
    account.use(forget_with_a_listener, writes=True)
    assert heard and not (account.folder / shadow.FILE).exists()


def test_entries_expire_after_30_days_and_the_file_needs_the_key(account):
    message(account)
    trial = shadow.Trial(account.folder, account.key, "ana", account.ranker)
    per = trial.data()["periods"]["1"]
    per["entries"][0]["t"] = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=31)).isoformat(
        timespec="seconds")
    trial._dirty = True
    trial.after()
    per = data_of(account)["periods"]["1"]
    assert per["entries"] == [] and per["counts"]["dropped_expiry"] == 1
    other = shadow.Trial(account.folder, os.urandom(32), "ana", account.ranker)
    with pytest.raises(ValueError):
        other.data()


def test_a_failure_in_the_shadow_is_counted_never_raised(account, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(adaptive_context, "select", broken)
    answer = message(account)
    assert answer == account.use(lambda m: m.recall(QUERY, 20))
    assert data_of(account)["periods"]["1"]["counts"]["errors"] == {"RuntimeError": 1}
    unreadable = shadow.Trial(account.folder, os.urandom(32), "ana", account.ranker)
    call = shadow.Call("message", QUERY, "c1", SMALL)
    assert account.use(lambda m: unreadable.observe(m, call, lambda: "the answer")) == "the answer"


def test_the_report_has_no_words_ids_queries_or_project_names(account):
    message(account)
    message(account, "¿Qué hay de Jade?")
    pending(account)
    summary = account.use(lambda m: m.adaptive.summary(m))
    text = json.dumps(summary, ensure_ascii=False)
    ids = account.use(lambda m: [r.id for r in m.store.all()])
    short = adaptive_context._short_ids(ids)
    assert not any(i in text or short[i] in text for i in ids)
    for word in ("Basalto", "Jade", "Rubí", "demo", "Qué", "falta", "pending work"):
        assert word not in text
    period = summary["periods"]["1"]
    assert period["counts"]["message"] == 2 and period["counts"]["joined"] == 1 and period["tags"]["included"] == 0
    assert period["ms"]["c8"]["n"] == 2 and period["mean"]["m"] == len(NOTES)


def test_the_tag_count_reads_only_memories_an_app_wrote_in_the_period(account):
    def write(m):
        m.remember("Acme pasa a fase de pruebas.", kind="fact", project="Acme", author="Claude")
        m.remember("Acme: falta el contrato.", kind="pending", project="Acme", author="Claude")
        m.remember("Acme: llamar a Marta.", project="Acme", author="ChatGPT")
        m.remember("Escrito en la página.", kind="fact", project="Acme", author="the user")
        m.remember("Me gusta el té.", author="Claude")
        return "ok"

    message(account)  # the period starts
    account.use(write, writes=True)
    period = account.use(lambda m: m.adaptive.summary(m))["periods"]["1"]
    assert period["tags"]["included"] == 4
    assert (period["tags"]["with_project"], period["tags"]["with_kind"], period["tags"]["with_both"]) == (
        0.75, 0.5, 0.5)
    assert period["tags"]["kinds"] == {"fact": 1, "none": 2, "pending": 1}
    assert period["tags"]["active_project_weeks"] == 1 and period["tags"]["with_status"] == 0.0


def test_the_reservoir_is_algorithm_r_with_the_periods_seed():
    def run(seed, n=200):
        per = {"seed": seed, "seen": 0, "entries": [], "review": None}
        for k in range(n):
            shadow.Trial._sample(per, {"uid": str(k)})
        return [e["uid"] for e in per["entries"]], per["seen"]

    kept, seen = run("a")
    assert len(kept) == shadow.RESERVOIR and seen == 200 and len(set(kept)) == shadow.RESERVOIR
    assert run("a") == (kept, seen) and run("b")[0] != kept
    first = sum("0" in run(f"s{k}")[0] for k in range(300)) / 300
    last = sum("199" in run(f"s{k}")[0] for k in range(300)) / 300
    assert abs(first - 0.3) < 0.1 and abs(last - 0.3) < 0.1  # each call kept with probability 60/200


# 5. Periods and the blind review.

def test_the_review_is_blind_until_every_packet_is_rated_then_final(account, monkeypatch):
    for query in (QUERY, "¿Qué hay de Jade?", "¿Cómo va Rubí?"):
        message(account, query)
    assert account.use(lambda m: m.adaptive.review("1")) is None  # not while it is collected
    monkeypatch.setenv(shadow.PERIOD, "review")
    trial = shadow.Trial(account.folder, account.key, "ana", account.ranker)
    data = trial.data()
    assert data["current"] is None and data["periods"]["1"]["end"]
    per = data["periods"]["1"]
    review = trial.review("1")
    for entry in per["entries"]:
        letters = review["keys"][entry["uid"]]
        assert len(letters) == len({frozenset(entry["arms"][arm]) for arm in shadow.ARMS})
        assert sorted(arm for arms in letters.values() for arm in arms) == sorted(shadow.ARMS)
    first, second, third = per["entries"]
    assert trial.answer("1", first["uid"], False)
    rates = {letter: {"score": 2 if "C8" in arms else 0, "misleading": "M" in arms and "C8" not in arms}
             for letter, arms in review["keys"][second["uid"]].items()}
    assert trial.answer("1", second["uid"], True, rates)
    assert not trial.answer("1", third["uid"], True, {"Z": {"score": 2, "misleading": False}})
    assert not trial.reveal("1") and not review["revealed"] and not trial.complete(per)  # one is unrated
    rates = {letter: {"score": 1, "misleading": False} for letter in review["keys"][third["uid"]]}
    assert trial.answer("1", third["uid"], True, rates)
    assert trial.reveal("1") and not trial.answer("1", first["uid"], True, rates)
    tallies = review["tallies"]
    assert tallies["needs_memory"] == 2 and tallies["not_needed"] == 1
    shared = any("M" in arms and "C8" in arms for arms in review["keys"][second["uid"]].values())
    assert tallies["C8_vs_M"] == {"wins": int(not shared), "losses": 0, "ties": 1 + int(shared)}
    assert tallies["misleading"]["M"] == int(not shared) and tallies["misleading"]["C8"] == 0
    assert tallies["regressions"] == 0
    trial.after()
    # A period that ends can be extended once: it starts again where it was.
    monkeypatch.setenv(shadow.PERIOD, "1")
    data = data_of(account)
    assert data["current"] == "1" and data["periods"]["1"]["end"] is None and len(data["periods"]["1"]["reopened"]) == 1


def test_the_review_page_shows_the_message_then_packets_without_ids_or_arms(account, monkeypatch):
    message(account)
    monkeypatch.setenv(shadow.PERIOD, "review")

    def page(params):
        return account.use(lambda m: m.adaptive.page(m, params, "tok", hidden))

    title, body = page({"period": "1", "i": "0"})
    assert "Revisión del periodo 1" in title and "¿Este mensaje necesita algo de la memoria" in body
    assert "Basalto" in body and "Paquete" not in body
    entry = data_of(account)["periods"]["1"]["entries"][0]
    form = {"action": "s10_needs", "period": "1", "uid": entry["uid"], "i": "0", "needs": "yes"}
    assert account.use(lambda m: m.adaptive.on_form(m, form)).startswith("/memory?")
    _, body = page({"period": "1", "i": "0"})
    ids = account.use(lambda m: [r.id for r in m.store.all()])
    assert "Paquete A" in body and "¿Contiene algo que llevaría a un error" in body
    assert not any(i in body for i in ids) and "C8" not in body and "Clave" not in body
    assert "Día 3, proyecto Basalto" in body and "2026-01-04 · pending · Basalto — " in body



def test_the_end_deletes_the_file_and_drops_the_cache_and_nothing_comes_back(account, monkeypatch):
    message(account)
    assert (account.folder / shadow.FILE).exists()
    assert account.use(lambda m: m.adaptive.on_form(m, {"action": "s10_end"})) is None  # not before the end
    monkeypatch.setenv(shadow.PERIOD, shadow.ENDING)
    title, body = account.use(lambda m: m.adaptive.page(m, {}, "tok", hidden))
    assert "Terminar la prueba" in body and "Preparar la caché" not in body
    assert account.use(lambda m: m.adaptive.on_form(m, {"action": "s10_end"}), writes=True) == "/memory"
    assert not (account.folder / shadow.FILE).exists()
    has_cache = account.use(lambda m: adaptive_context._has_table(m.store._conn))
    assert not has_cache
    account.use(lambda m: m.remember("Jade: llegó la madera.", kind="fact", project="Jade"), writes=True)
    account.use(lambda m: m.forget([m.store.all()[0].id]), writes=True)
    message(account)  # between periods: nothing collected
    assert not (account.folder / shadow.FILE).exists()
    assert not account.use(lambda m: adaptive_context._has_table(m.store._conn))
    assert len(account.use(lambda m: m.store.all())) == len(NOTES)


def test_removing_the_account_removes_its_trial(account, tmp_path):
    from src.infinito3.remote import People
    from src.infinito3.remote_accounts import Accounts

    message(account)
    assert (account.folder / shadow.FILE).exists()
    assert Accounts(People(tmp_path / "people").folder).remove("ana")
    assert not (account.folder / shadow.FILE).exists()


# 6. Over the server, with the real hook.

class ServerRanker(Ranker):
    def warm(self):
        return None


@pytest.fixture
def shadow_server(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("mcp.server.mcpserver")
    pytest.importorskip("cryptography")
    pytest.importorskip("httpx2")
    uvicorn = pytest.importorskip("uvicorn")
    from src.infinito3 import semantic
    from src.infinito3.remote import People, build_app

    ranker = ServerRanker(tmp_path / "ranker")
    monkeypatch.setattr(semantic, "ranker_from", lambda _folder: ranker)
    monkeypatch.setattr("src.infinito3.remote_accounts.SIGNUP_MIN_SECONDS", 0)
    opt_in(monkeypatch, "1", "ana")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    people = People(tmp_path / "people")
    running = uvicorn.Server(uvicorn.Config(build_app(people, base), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        time.sleep(0.05)
    yield SimpleNamespace(base=base, people=people, ranker=ranker, tmp=tmp_path)
    running.should_exit = True
    thread.join(timeout=10)


def connect(base, steps, *, name, mode="signin"):
    """An app ("Prueba") that signs in and calls tools; returns its instructions, its tools and the answers."""
    import anyio
    import httpx2
    from mcp import ClientSession
    from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared.auth import OAuthClientMetadata
    from urllib.parse import parse_qs, urlparse

    from tests.test_remote_accounts_v3 import Storage, sign_in_page

    seen = {}

    async def redirect(url):
        seen["authorize"] = url

    async def callback():
        answer, _ = await anyio.to_thread.run_sync(
            lambda: sign_in_page(base, seen["authorize"], mode=mode, name=name, password=PASSWORD))
        query = parse_qs(urlparse(answer.headers["location"]).query)
        return AuthorizationCodeResult(code=query["code"][0], state=query.get("state", [None])[0])

    auth = OAuthClientProvider(f"{base}/mcp", OAuthClientMetadata(
        client_name="Prueba", redirect_uris=["http://localhost:3030/callback"]), Storage(), redirect, callback)

    async def run():
        async with httpx2.AsyncClient(auth=auth, timeout=60) as http:
            async with streamable_http_client(f"{base}/mcp", http_client=http) as (read, write):
                async with ClientSession(read, write) as client:
                    started = await client.initialize()
                    tools = {tool.name: tool.description for tool in (await client.list_tools()).tools}
                    answers = [(await client.call_tool(tool, arguments)).content[0].text for tool, arguments in steps]
                    return started.instructions, tools, answers

    return anyio.run(run)


def test_over_the_server_the_hook_gets_the_same_words_and_period_2_reaches_only_its_account(shadow_server, monkeypatch):
    import io

    from tests.test_remote_accounts_v3 import sign_this_computer_in
    from tests.test_remote_memory_page_v3 import browser, csrf_of, enter

    base = shadow_server.base
    items = [{"statement": f"{text} Nota {k} sobre el taller, con detalle suficiente para ocupar sitio en el paquete.",
              **({"kind": kind if kind != "status" else "fact"} if kind else {}),
              **({"project": project} if project else {})}
             for k in range(8) for text, kind, project, _ in NOTES[:9]]
    _, _, (said,) = connect(base, [("remember_many", {"items": items})], name="ana", mode="signup")
    assert said.startswith(f"Remembered {len(items)} of {len(items)}."), said
    connect(base, [("remember", {"statement": "Me gusta el café solo."})], name="luis", mode="signup")
    sign_this_computer_in(base, shadow_server.tmp, monkeypatch)

    def hook(prompt):
        out = io.StringIO()
        event = json.dumps({"prompt": prompt, "transcript_path": str(shadow_server.tmp / "none.jsonl"),
                            "hook_event_name": "UserPromptSubmit"}, ensure_ascii=False)
        remote_client.context(io.BytesIO(event.encode("utf-8")), out)
        return out.getvalue()

    shadowed = hook(QUERY)
    monkeypatch.delenv(shadow.FLAG)
    plain = hook(QUERY)
    monkeypatch.setenv(shadow.FLAG, "on")
    assert shadowed == plain and remote_client.PENDING_HEADER in json.loads(plain)["hookSpecificOutput"][
        "additionalContext"]

    from src.infinito3.remote_accounts import Accounts

    accounts = Accounts(shadow_server.people.folder)
    key = accounts.open("ana", PASSWORD)
    folder = accounts.memory_folder("ana")
    trial = shadow.Trial(folder, key, "ana", shadow_server.ranker)
    per = trial.data()["periods"]["1"]
    row = row_of(per)
    assert per["counts"]["message"] == 1 and per["counts"]["pending"] == 1 and per["counts"]["joined"] == 1
    assert row["first"] == 1 and 0 < row["m"] < len(items) and 0 < row["c8"] < len(items) and row["equal"] == 0
    assert per["entries"][0]["query"] == QUERY and per["entries"][0]["first"] is True
    assert not (accounts.memory_folder("luis") / shadow.FILE).exists()
    assert shadow.FILE not in __import__("src.infinito3.remote_backup", fromlist=["PERSON_FILES"]).PERSON_FILES

    # Period 2: ana's apps get its texts and may store status; luis's get master's.
    monkeypatch.setenv(shadow.PERIOD, "2")
    told, tools, (stored,) = connect(base, [("remember", {"statement": "Basalto pasa a fase de pruebas.",
                                                          "kind": "status", "project": "Basalto"})], name="ana")
    assert shadow.INSTRUCTION_LINE in told and shadow.MASTER_LINE not in told
    assert tools["remember"] == shadow.TEXTS["remember"] and tools["remember_many"] == shadow.TEXTS["remember_many"]
    assert stored.startswith("Remembered")
    told, tools, (refused,) = connect(base, [("remember", {"statement": "Mi proyecto pasa a pruebas.",
                                                           "kind": "status", "project": "Casa"})], name="luis")
    assert shadow.MASTER_LINE in told and tools["remember"] == TOOL_DESCRIPTIONS["remember"]
    assert refused.startswith("Not stored")

    # The page: luis has no such page; ana sees her trial, and the review once the period ends.
    with browser() as client:
        enter(client, base, "luis")
        assert client.get(f"{base}/memory", params={"view": "sombra"}).status_code == 404
    monkeypatch.setenv(shadow.PERIOD, "review")
    with browser() as client:
        enter(client, base, "ana")
        guidelines = client.get(f"{base}/memory", params={"view": "guidelines"})
        assert "remember its new status" not in guidelines.text  # between periods, master's words
        page = client.get(f"{base}/memory", params={"view": "sombra"})
        assert page.status_code == 200 and "Prueba en sombra" in page.text and "Revisar" in page.text
        review = client.get(f"{base}/memory", params={"view": "sombra", "period": "1", "i": "0"})
        assert "¿Este mensaje necesita algo de la memoria" in review.text
        answered = client.post(f"{base}/memory", data={"action": "s10_needs", "csrf": csrf_of(review), "period": "1",
                                                       "uid": per["entries"][0]["uid"], "i": "0", "needs": "no"})
        assert answered.status_code == 200 and "Ver la clave" in answered.text
        revealed = client.post(f"{base}/memory", data={"action": "s10_reveal", "csrf": csrf_of(answered),
                                                       "period": "1"})
        assert "Revisado" in revealed.text
        forged = client.post(f"{base}/memory", data={"action": "s10_reveal", "csrf": "x", "period": "1"})
        assert forged.status_code in (400, 403)
    monkeypatch.setenv(shadow.PERIOD, "2")
    with browser() as client:
        enter(client, base, "ana")
        assert "remember its new status" in client.get(f"{base}/memory", params={"view": "guidelines"}).text
