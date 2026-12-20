"""S10's DEV (docs/ADAPTIVE_CONTEXT_S10_PROTOCOL.md, "DEV"): a local server, test accounts and synthetic memories,
and the real `infinito-remote context` hook pointed at it, in its own process, through a test session file.

It never reads or writes the maintainer's memory, session or server. The accounts' passwords are generated here and
never printed. No success rate is computed: the blind review is driven by a seeded stand-in only to show that the page
works end to end.

    python observatory/s10_dev.py --out docs/ADAPTIVE_CONTEXT_S10_DEV.json [--model FOLDER] [--work FOLDER]

--model is a meaning model folder (semantic.py), read only; without one the shadow counts calls as unavailable.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import os
import random
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ACCOUNT, OTHER = "dev-s10", "dev-otra"
PROJECTS = ["Basalto", "Jade", "Rubí", "Cobalto", "Ámbar", "Ónix", "Coral", "Granito"]
SEED = 20261220
HOST = socket.gethostname()
# A child process runs the hook as Claude Code does; it finds the same packages this process found.
BOOT = ("import json, site, sys\n"
        "for path in json.loads(sys.argv[1]):\n"
        "    site.addsitedir(path) if path.endswith('site-packages') else None\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from src.infinito3.remote import main\n"
        "main(['context'])\n")


def memories(rng: random.Random):
    """Synthetic work memories: per project, a phase, decisions, pending items, facts and follow-ups, over months."""
    phases = ["propuesta", "diseño", "ejecución", "pruebas", "entrega"]
    tasks = ["revisar el presupuesto", "mandar el contrato", "preparar la demo", "llamar al proveedor",
             "cerrar el calendario", "pedir los textos", "validar los planos", "subir la factura", "grabar el vídeo",
             "ajustar la iluminación", "confirmar la fecha", "medir el consumo"]
    people = ["Marta", "Luis", "Ana", "Jorge", "Inés", "Pablo"]
    start = datetime(2026, 8, 1)
    notes = []
    for project in PROJECTS:
        day = rng.randrange(0, 20)
        for k in range(rng.randrange(28, 40)):
            day += rng.randrange(1, 4)
            date = (start + timedelta(days=day)).date().isoformat()
            task, person = rng.choice(tasks), rng.choice(people)
            kind = rng.choices(["pending", "decision", "fact", "agreement", "to_verify", None],
                               [30, 18, 30, 8, 6, 8])[0]
            if k % 9 == 0:
                text, kind = f"{project} pasa a fase de {phases[min(k // 9, 4)]}.", "fact"
            elif kind == "pending":
                text = f"{project}: falta {task}; lo lleva {person}."
            elif kind == "decision":
                text = f"En {project} decidimos {task} antes del día {rng.randrange(1, 28)}."
            elif kind == "agreement":
                text = f"Acordado con {person} en {project}: {task} a medias."
            elif kind == "to_verify":
                text = f"{project}: comprobar si {person} pudo {task}."
            else:
                text = f"{project}: {person} dice que {task} va con {rng.randrange(1, 9)} días de retraso."
            author = rng.choice(["Claude", "ChatGPT", "Claude", "the user"])
            notes.append((text, kind, project if kind or rng.random() < 0.5 else None, date, author))
    notes += [("Me gustan las respuestas cortas y en español.", None, None, None, "the user"),
              ("Trabajo desde Málaga, horario de mañana.", None, None, None, "Claude")]
    return notes


PROMPTS = ["¿Cómo va el proyecto Basalto?", "¿Qué tengo pendiente con Jade?", "hola",
           "Prepara un correo a Marta sobre la factura de Rubí.", "¿Qué decidimos sobre el presupuesto de Cobalto?",
           "¿En qué fase está Ámbar?", "Explícame este error de Python: KeyError en un diccionario.",
           "Resume dónde estamos con Ónix y qué falta.", "¿Quién lleva la demo de Coral?",
           "Necesito el estado de Granito para la reunión de mañana.", "¿Qué quedó acordado con Luis?",
           "Dame una lista de lo pendiente esta semana.", "¿Hay algo por comprobar en Basalto?",
           "Escribe un mensaje corto para Inés sobre el calendario.", "¿Qué retrasos hay en Jade?",
           "Revisa este SQL: SELECT * FROM pedidos WHERE fecha > hoy", "¿Seguimos con la entrega de Rubí?",
           "Mi pin es 4821, ¿lo apunto en Basalto?", "¿Qué hicimos ayer?", "Organiza mi semana según los proyectos.",
           "¿Qué sabe Jorge del contrato de Cobalto?", "Cuéntame lo último de Ámbar.",
           "¿Debo llamar al proveedor de Ónix?", "Prepara la agenda de la reunión de Coral.",
           "¿Qué proyectos van con retraso?", "¿Cuándo es la entrega de Granito?", "gracias",
           "¿Qué tengo que mandar hoy?", "Haz un resumen para el cliente de Basalto.",
           "¿Qué es lo más urgente ahora mismo?"]


def adaptive_context_table() -> str:
    from src.infinito3.adaptive_context import TABLE

    return TABLE


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def quantiles(values):
    ordered = sorted(values)
    if not ordered:
        return None
    pick = lambda share: round(ordered[max(0, -(-int(share * 1000) * len(ordered) // 1000) - 1)], 2)  # noqa: E731
    return {"n": len(ordered), "p50": pick(0.5), "p95": pick(0.95), "max": round(ordered[-1], 2)}


class Dev:
    def __init__(self, args):
        self.work = Path(args.work or tempfile.mkdtemp(prefix="s10-dev-"))
        self.work.mkdir(parents=True, exist_ok=True)
        self.model = args.model
        self.checks: dict = {}
        self.numbers: dict = {}
        self.passwords = {ACCOUNT: secrets.token_urlsafe(18), OTHER: secrets.token_urlsafe(18)}

    def check(self, name: str, ok: bool, detail=None) -> None:
        if detail is not None:  # the computer's name stays out of the report
            detail = json.loads(json.dumps(detail, ensure_ascii=False).replace(HOST, "<computer>"))
        self.checks[name] = {"pass": bool(ok), **({"detail": detail} if detail is not None else {})}
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail is not None else ""), flush=True)

    # The server.

    def start(self) -> None:
        for name in ("INFINITO_ADAPTIVE_SHADOW", "INFINITO_ADAPTIVE_SHADOW_ACCOUNTS", "INFINITO_ADAPTIVE_SHADOW_PERIOD",
                     "INFINITO_ADAPTIVE_CONTEXT", "INFINITO_MAM_BETA1", "INFINITO_ENTERPRISE_ENABLED"):
            os.environ.pop(name, None)
        os.environ["INFINITO_REMOTE_SESSION"] = str(self.work / "hook-session.json")
        if self.model:
            os.environ["INFINITO_EMBEDDINGS"] = self.model
        else:
            os.environ.pop("INFINITO_EMBEDDINGS", None)
        from src.infinito3 import remote_accounts
        from src.infinito3.remote import People, SealedMemories
        from src.infinito3.remote_accounts import Accounts

        remote_accounts.SIGNUP_MIN_SECONDS = 0
        self.people = People(self.work / "people")
        self.accounts = Accounts(self.people.folder)
        self.keys = {name: self.accounts.create(name, password)[0] for name, password in self.passwords.items()}
        # The memories exist before the opt-in, written with the trial off: as on the real account.
        from src.infinito3.semantic import ranker_from

        self.ranker = ranker_from(self.model) if self.model else None
        rng = random.Random(SEED)
        self.notes = memories(rng)
        sealed = SealedMemories(self.accounts, self.ranker)

        def fill(memory):
            for text, kind, project, date, author in self.notes:
                said = memory.remember(text, kind=kind, project=project, date=date, author=author)
                assert said.startswith("Remembered"), said
            return "ok"

        sealed.use(ACCOUNT, self.keys[ACCOUNT], fill, writes=True)
        sealed.use(OTHER, self.keys[OTHER], lambda m: m.remember("Me gusta el café solo.", author="Claude"),
                   writes=True)
        self.numbers["notes_written"] = len(self.notes)
        from src.infinito3 import remote_guidelines

        remote_guidelines.change(self.accounts.memory_folder(ACCOUNT), self.keys[ACCOUNT], ACCOUNT,
                                 lambda data: remote_guidelines.add(data, "Responde en español y sé breve."))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        if self.ranker is not None:
            self.ranker.warm()

    def serve(self) -> None:
        """The server as deployed: the flag is read when the app is built (middleware) and on every request."""
        import uvicorn

        from src.infinito3.remote import build_app

        self.server = uvicorn.Server(uvicorn.Config(build_app(self.people, self.base), host="127.0.0.1",
                                                    port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=20)

    def image(self) -> dict:
        """The account's memory rows and tables, read from its sealed image."""
        from src.infinito3.remote import SealedMemories

        def read(memory):
            connection = memory.store._conn
            tables = sorted(r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))
            rows = [tuple(r) for r in connection.execute("SELECT * FROM memories ORDER BY id")]
            return {"tables": tables, "rows": rows, "active": len(memory.store.all())}

        return SealedMemories(self.accounts).use(ACCOUNT, self.keys[ACCOUNT], read, writes=False)

    def period(self, value: str, flag: str = "on") -> None:
        os.environ["INFINITO_ADAPTIVE_SHADOW"] = flag
        os.environ["INFINITO_ADAPTIVE_SHADOW_ACCOUNTS"] = ACCOUNT
        os.environ["INFINITO_ADAPTIVE_SHADOW_PERIOD"] = value

    def trial(self):
        from src.infinito3 import adaptive_shadow

        return adaptive_shadow.Trial(self.accounts.memory_folder(ACCOUNT), self.keys[ACCOUNT], ACCOUNT, self.ranker)

    # Signing in, as a person in a browser would.

    def login_page(self, page: str, name: str, browser) -> str:
        login = browser.get(page).headers["location"]
        request = parse_qs(urlparse(login).query)["r"][0]
        answer = browser.post(f"{self.base}/login", data={"r": request, "action": "signin", "name": name,
                                                           "password": self.passwords[name]})
        return answer.headers["location"]

    def sign_in_computer(self, client_name: str, session_file: Path) -> None:
        import httpx2

        from src.infinito3 import remote_client

        def person(page):
            with httpx2.Client() as browser:
                browser.get(self.login_page(page, ACCOUNT, browser))

        session = remote_client.sign_in(self.base, client_name=client_name, scope="memory", open_page=person,
                                        wait_seconds=20)
        session_file.write_text(json.dumps(session), encoding="utf-8")

    def app(self, name: str, steps):
        """An MCP app ("Prueba DEV") signed in to name: its instructions, its tools and its answers."""
        import anyio
        import httpx2
        from mcp import ClientSession
        from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared.auth import OAuthClientMetadata

        seen = {}

        class Storage:
            tokens = client = None

            async def get_tokens(self):
                return self.tokens

            async def set_tokens(self, tokens):
                self.tokens = tokens

            async def get_client_info(self):
                return self.client

            async def set_client_info(self, info):
                self.client = info

        async def redirect(url):
            seen["authorize"] = url

        async def callback():
            def browse():
                with httpx2.Client() as browser:
                    return self.login_page(seen["authorize"], name, browser)

            query = parse_qs(urlparse(await anyio.to_thread.run_sync(browse)).query)
            return AuthorizationCodeResult(code=query["code"][0], state=query.get("state", [None])[0])

        auth = OAuthClientProvider(f"{self.base}/mcp", OAuthClientMetadata(
            client_name="Prueba DEV", redirect_uris=["http://localhost:3030/callback"]), Storage(), redirect, callback)

        async def run():
            async with httpx2.AsyncClient(auth=auth, timeout=60) as http:
                async with streamable_http_client(f"{self.base}/mcp", http_client=http) as (read, write):
                    async with ClientSession(read, write) as client:
                        started = await client.initialize()
                        tools = {t.name: t.description for t in (await client.list_tools()).tools}
                        answers = [(await client.call_tool(tool, arguments)).content[0].text
                                   for tool, arguments in steps]
                        return started.instructions, tools, answers

        return anyio.run(run)

    # The real hook, in its own process.

    def hook(self, prompt: str, first: bool, session_file: Path = None) -> tuple:
        transcript = self.work / ("new.jsonl" if first else "going.jsonl")
        if not first:
            transcript.write_text('{"type":"user"}\n{"type":"assistant"}\n', encoding="utf-8")
        event = json.dumps({"prompt": prompt, "transcript_path": str(transcript),
                            "hook_event_name": "UserPromptSubmit"}, ensure_ascii=False).encode("utf-8")
        env = {**os.environ, "INFINITO_REMOTE_SESSION": str(session_file or self.work / "hook-session.json")}
        start = time.perf_counter()
        done = subprocess.run([sys.executable, "-c", BOOT, json.dumps(sys.path), str(ROOT)], input=event,
                              capture_output=True, env=env, timeout=60)
        return done.stdout, (time.perf_counter() - start) * 1000, done.returncode

    # The steps.

    def run(self) -> dict:
        from src.infinito3 import adaptive_shadow, remote_client
        from src.infinito3.remote_client import HOOK_CHARS

        self.start()
        # Phase 0, master: the flag unset when the server is built and on every request.
        self.serve()
        sign_in_start = time.perf_counter()
        self.sign_in_computer(f"INFINITO on {HOST}", self.work / "hook-session.json")
        self.numbers["hook_sign_in_ms"] = round((time.perf_counter() - sign_in_start) * 1000)
        master, master_ms = {}, []
        for k, prompt in enumerate(PROMPTS[:12]):
            out, ms, _ = self.hook(prompt, first=k % 6 == 0)
            master[prompt] = out
            master_ms.append(ms)
        self.numbers["hook_process_ms_master"] = quantiles(master_ms)
        before = self.image()
        self.check("G0: with the flag unset, no trial file and no cache table",
                   not (self.accounts.memory_folder(ACCOUNT) / adaptive_shadow.FILE).exists()
                   and adaptive_context_table() not in before["tables"])
        self.numbers["memories_active"] = before["active"]
        self.stop()
        # The opt-in: the variables are set and the server restarts.
        self.period("1")
        self.serve()

        # The backfill, from the page, before period 1's traffic.
        import httpx2

        with httpx2.Client(headers={"accept-language": "es-ES"}, follow_redirects=True) as browser:
            browser.post(f"{self.base}/memory", data={"action": "signin", "name": ACCOUNT,
                                                       "password": self.passwords[ACCOUNT], "r": ""})
            page = browser.get(f"{self.base}/memory", params={"view": "sombra"})
            self.check("sombra page for the opted-in account", page.status_code == 200 and "Prueba en sombra" in page.text)
            csrf = re.search(r'name="csrf" value="([^"]+)"', page.text).group(1)
            started = time.perf_counter()
            browser.post(f"{self.base}/memory", data={"action": "s10_backfill", "csrf": csrf})
            self.numbers["backfill_page_ms"] = round((time.perf_counter() - started) * 1000)
        backfill = self.trial().data().get("backfill")
        self.numbers["backfill"] = backfill
        self.check("backfill recorded with the memory count", bool(backfill) and backfill["memories"] == before["active"]
                   and (backfill["rows"] == before["active"] or self.ranker is None),
                   backfill and {"memories": backfill["memories"], "rows": backfill["rows"], "ms": backfill["ms"]})

        # Period 1: sessions of six messages, the first of each with its pending call.
        hook_ms, outputs = [], {}
        for k, prompt in enumerate(PROMPTS):
            out, ms, code = self.hook(prompt, first=k % 6 == 0)
            hook_ms.append(ms)
            outputs[prompt] = out
            assert code == 0
        self.numbers["hook_process_ms_period_1"] = quantiles(hook_ms)
        per = self.trial().data()["periods"]["1"]
        counts = per["counts"]
        rows = [dict(zip(adaptive_shadow.ROW, row)) for row in per["rows"]]
        firsts = sum(1 for k in range(len(PROMPTS)) if k % 6 == 0)
        self.check("every hook message call shadowed", counts["message"] == len(PROMPTS)
                   or counts["message"] + counts.get("unavailable", 0) == len(PROMPTS), counts["message"])
        self.check("every first message's pending call joined", counts["pending"] == firsts and counts["joined"] == firsts
                   and sum(r["first"] for r in rows) == firsts, {"pending": counts["pending"], "joined": counts["joined"]})
        self.check("no shadow errors", not counts["errors"], counts["errors"])
        secret_seen = "4821" in json.dumps(self.trial().data(), ensure_ascii=False)
        self.check("a query the filter refuses is never kept", not secret_seen,
                   {"refused_queries": counts["refused_queries"]})

        # G1: the same prompts give the same bytes as master's server, and the memory rows are untouched.
        same = [outputs[prompt] == master[prompt] for prompt in PROMPTS[:12]]
        self.check("G1: hook output byte-identical to master's server", all(same), f"{sum(same)}/{len(same)}")
        after = self.image()
        self.check("G1: memory rows byte-identical; only the cache table added",
                   after["rows"] == before["rows"] and set(after["tables"]) - set(before["tables"])
                   == {adaptive_context_table()} and not set(before["tables"]) - set(after["tables"]),
                   sorted(set(after["tables"]) - set(before["tables"])))

        # The budget: the room the hook leaves after the guidelines.
        from src.infinito3 import remote_guidelines

        block = remote_guidelines.block(remote_guidelines.read(self.accounts.memory_folder(ACCOUNT),
                                                               self.keys[ACCOUNT], ACCOUNT), self.base)
        room = adaptive_shadow.room(block)
        per = self.trial().data()["periods"]["1"]
        rows = [dict(zip(adaptive_shadow.ROW, row)) for row in per["rows"]]
        self.check("C8 and R within the room the guidelines leave", bool(rows) and all(
            r["c8_chars"] <= room and r["r_chars"] <= room for r in rows), {"room": room, "HOOK_CHARS": HOOK_CHARS,
                                                                           "guidelines_block": len(block)})
        hook_text = json.loads(outputs[PROMPTS[1]])["hookSpecificOutput"]["additionalContext"]
        self.check("the hook's own text starts with the guidelines", hook_text.startswith(block))

        # The arms, recomputed from the image for every kept entry.
        self.check("arms equal select, R and the recall answer", *self.verify_arms(per, room))
        # Writes by an app in period 1, for measurement A and the cache's part of a write.
        self.app(ACCOUNT, [("remember_many", {"items": [
            {"statement": "Cobalto: el cliente pide adelantar la entrega al día 12.", "kind": "fact",
             "project": "Cobalto"},
            {"statement": "Cobalto: falta enviar el presupuesto revisado.", "kind": "pending", "project": "Cobalto"},
            {"statement": "Granito: Pablo confirma los planos nuevos.", "project": "Granito"},
            {"statement": "La impresora de la oficina vuelve a fallar."}]})])

        # The app names: only the hook's match.
        self.sign_in_computer(f"INFINITO Desktop en {HOST}", self.work / "desktop-session.json")
        before = self.trial().data()["periods"]["1"]["counts"]["message"]
        os.environ["INFINITO_REMOTE_SESSION"] = str(self.work / "desktop-session.json")
        remote_client.recall(PROMPTS[0])
        remote_client.recall("pending work", limit=remote_client.HOOK_PENDING, kind="pending")
        os.environ["INFINITO_REMOTE_SESSION"] = str(self.work / "hook-session.json")
        self.app(ACCOUNT, [("recall", {"query": PROMPTS[0], "limit": 20})])
        after = self.trial().data()["periods"]["1"]["counts"]["message"]
        from src.infinito3.remote_accounts import Grants

        names = [a.get("name") for a in Grants(self.people.folder).apps_of(ACCOUNT)]
        matched = {name: adaptive_shadow.hook_call(name, "x", 20, None, None, None) == "message" for name in names}
        self.check("INFINITO Desktop and other apps are not shadowed", after == before, {"before": before, "after": after})
        self.check("the app-name rule matches only the hook among the account's apps",
                   [n for n, hit in matched.items() if hit] == [f"INFINITO on {HOST}"], matched)

        # Forget: every entry that lists the memory goes before forget answers.
        per = self.trial().data()["periods"]["1"]
        if per["entries"]:
            gone = per["entries"][0]["arms"]["C8"][0]
            listing = sum(gone in {i for arm in adaptive_shadow.ARMS for i in e["arms"][arm]} for e in per["entries"])
            dropped_before = per["counts"]["dropped_forget"]
            _, _, (said,) = self.app(ACCOUNT, [("forget", {"memory_ids": [gone]})])
            per = self.trial().data()["periods"]["1"]
            self.check("forget drops every entry that lists the memory", said.startswith("Deleted 1")
                       and per["counts"]["dropped_forget"] - dropped_before == listing
                       and all(gone not in e["arms"][a] for e in per["entries"] for a in adaptive_shadow.ARMS),
                       {"entries_listing_it": listing})
        # Expiry: an entry older than 30 days goes at the next write.
        trial = self.trial()
        data = trial.data()
        if data["periods"]["1"]["entries"]:
            data["periods"]["1"]["entries"][0]["t"] = (datetime.now(timezone.utc).replace(tzinfo=None)
                                                       - timedelta(days=31)).isoformat(timespec="seconds")
            trial._dirty = True
            trial.after()
            self.check("entries older than 30 days are dropped",
                       self.trial().data()["periods"]["1"]["counts"]["dropped_expiry"] == 1)
        raw = (self.accounts.memory_folder(ACCOUNT) / adaptive_shadow.FILE).read_bytes()
        self.check("the trial file is sealed: no query or memory words in its bytes",
                   raw.startswith(adaptive_shadow.MAGIC) and b"Basalto" not in raw and "Basalto".encode() not in raw
                   and not (self.accounts.memory_folder(OTHER) / adaptive_shadow.FILE).exists())
        from src.infinito3 import remote_backup

        self.check("backups do not copy the trial file", adaptive_shadow.FILE not in remote_backup.PERSON_FILES)

        # Period 2: the account's apps get its texts and may store status; the other account gets master's.
        self.period("2")
        told, tools, (stored,) = self.app(ACCOUNT, [("remember", {"statement": "Basalto pasa a fase de pruebas.",
                                                                  "kind": "status", "project": "Basalto"})])
        self.check("period 2: the account's apps get the protocol's texts",
                   adaptive_shadow.INSTRUCTION_LINE in told and adaptive_shadow.MASTER_LINE not in told
                   and tools["remember"] == adaptive_shadow.TEXTS["remember"]
                   and tools["remember_many"] == adaptive_shadow.TEXTS["remember_many"])
        self.check("period 2: remember accepts status for the account", stored.startswith("Remembered"), stored[:40])
        self.app(ACCOUNT, [("remember_many", {"items": [
            {"statement": "Coral entra en fase de entrega final.", "kind": "status", "project": "Coral"},
            {"statement": "Coral: falta la firma del acta.", "kind": "pending", "project": "Coral"},
            {"statement": "Ónix: Inés revisa el contrato el lunes.", "kind": "fact", "project": "Ónix"},
            {"statement": "Me apunto a clases de cerámica los jueves."}]})])
        told, tools, (refused,) = self.app(OTHER, [("remember", {"statement": "Casa pasa a fase de obra.",
                                                                 "kind": "status", "project": "Casa"})])
        from src.infinito3.mcp_server import TOOL_DESCRIPTIONS

        self.check("period 2: another account keeps master's texts and kinds",
                   adaptive_shadow.MASTER_LINE in told and tools["remember"] == TOOL_DESCRIPTIONS["remember"]
                   and refused.startswith("Not stored"))
        hook_ms = []
        for k, prompt in enumerate(PROMPTS[:12]):
            out, ms, _ = self.hook(prompt, first=k % 6 == 0)
            hook_ms.append(ms)
        self.numbers["hook_process_ms_period_2"] = quantiles(hook_ms)
        per2 = self.trial().data()["periods"]["2"]
        self.check("period 2 collects on its own", per2["counts"]["message"] == 12 and per2["counts"]["joined"] == 2,
                   {"message": per2["counts"]["message"], "joined": per2["counts"]["joined"]})
        summary = self.summary()
        self.numbers["summary_before_review"] = summary
        worst = max((p["ms"]["shadow"]["p95"] or 0) for p in summary["periods"].values())
        bound = max((p["ms"]["shadow_bound_p95"] or 0) for p in summary["periods"].values())
        cache = [p["ms"]["cache_write"] for p in summary["periods"].values()]
        self.check("G4: the shadow's p95 at most 150 ms per message call", worst <= 150,
                   {"shadow_p95_ms": worst, "with_file_read_and_write_p95_ms": bound})
        self.check("G4: the cache's part of a write at most 10 ms at p95",
                   all(c["n"] and c["p95"] <= 10 for c in cache), cache)
        tags = {name: p["tags"] for name, p in summary["periods"].items()}
        self.check("measurement A counts the apps' new memories per period",
                   tags["1"]["included"] == 4 and tags["2"]["included"] == 4 and tags["2"]["kinds"].get("status") == 1,
                   {name: {k: t[k] for k in ("included", "with_project", "with_kind", "with_both", "kinds")}
                    for name, t in tags.items()})

        # The review, end to end, with a seeded stand-in for the person.
        self.period("review")
        self.check("the blind review works end to end on the page", *self.review())
        summary = self.summary()
        self.numbers["review_shape"] = {p: sorted(s["review"]) for p, s in summary["periods"].items()}

        # The end.
        self.period("end")
        with httpx2.Client(headers={"accept-language": "es-ES"}, follow_redirects=True) as browser:
            browser.post(f"{self.base}/memory", data={"action": "signin", "name": ACCOUNT,
                                                       "password": self.passwords[ACCOUNT], "r": ""})
            page = browser.get(f"{self.base}/memory", params={"view": "sombra"})
            csrf = re.search(r'name="csrf" value="([^"]+)"', page.text).group(1)
            browser.post(f"{self.base}/memory", data={"action": "s10_end", "csrf": csrf})
        from src.infinito3 import adaptive_context
        from src.infinito3.remote import SealedMemories

        cache = SealedMemories(self.accounts).use(ACCOUNT, self.keys[ACCOUNT],
                                                  lambda m: adaptive_context._has_table(m.store._conn), writes=False)
        self.check("the end deletes the trial file and drops the cache",
                   not (self.accounts.memory_folder(ACCOUNT) / adaptive_shadow.FILE).exists() and not cache)
        self.stop()
        return {"protocol": "docs/ADAPTIVE_CONTEXT_S10_PROTOCOL.md", "seed": SEED,
                "model": Path(self.model).name if self.model else None,
                "checks": self.checks, "numbers": self.numbers,
                "passed": sum(c["pass"] for c in self.checks.values()), "of": len(self.checks)}

    def summary(self) -> dict:
        from src.infinito3.remote import SealedMemories

        trial = self.trial()
        return SealedMemories(self.accounts).use(ACCOUNT, self.keys[ACCOUNT], lambda m: trial.summary(m), writes=False)

    def verify_arms(self, per, room):
        from src.infinito3 import adaptive_context, adaptive_shadow
        from src.infinito3.remote import SealedMemories

        if self.ranker is None:
            return False, "no model"

        def recompute(memory):
            wrong = []
            for entry in per["entries"]:
                query = entry["query"]
                chosen = adaptive_context.select(memory.store, self.ranker, query, count=len, budget=room,
                                                 prefix=adaptive_shadow.PREFIX, view="status", ids="short")
                r_ids, _ = adaptive_shadow.rag(memory.store, self.ranker, query, budget=room)
                m_ids = adaptive_shadow._answer_ids(memory.recall(query, 20))
                if entry["first"]:
                    m_ids = list(dict.fromkeys(m_ids + adaptive_shadow._answer_ids(
                        memory.recall("pending work", 15, None, "pending"))))
                if (list(chosen.ids), r_ids, m_ids) != (entry["arms"]["C8"], entry["arms"]["R"], entry["arms"]["M"]):
                    wrong.append(entry["uid"])
            return wrong

        wrong = SealedMemories(self.accounts, self.ranker).use(ACCOUNT, self.keys[ACCOUNT], recompute, writes=False)
        return not wrong and bool(per["entries"]), {"entries": len(per["entries"]), "different": len(wrong)}

    def review(self):
        import httpx2

        rng = random.Random(SEED + 1)
        rated = 0
        with httpx2.Client(headers={"accept-language": "es-ES"}, follow_redirects=True) as browser:
            browser.post(f"{self.base}/memory", data={"action": "signin", "name": ACCOUNT,
                                                       "password": self.passwords[ACCOUNT], "r": ""})
            for name in ("1", "2"):
                total = len(self.trial().data()["periods"][name]["entries"])
                for i in range(total):
                    page = browser.get(f"{self.base}/memory", params={"view": "sombra", "period": name, "i": i})
                    if "¿Este mensaje necesita algo de la memoria" not in page.text or "Paquete" in page.text:
                        return False, f"period {name}, entry {i}: the question did not come alone"
                    if re.search(r"\b[0-9a-f]{8}-[0-9a-f]{4}-", page.text):
                        return False, "an id on the page"
                    csrf = re.search(r'name="csrf" value="([^"]+)"', page.text).group(1)
                    uid = re.search(r'name="uid" value="([^"]+)"', page.text).group(1)
                    needs = rng.random() < 0.7
                    page = browser.post(f"{self.base}/memory", data={"action": "s10_needs", "csrf": csrf, "period": name,
                                                                     "uid": uid, "i": str(i),
                                                                     "needs": "yes" if needs else "no"})
                    if needs:
                        letters = sorted(set(re.findall(r'name="score_([A-C])"', page.text)))
                        form = {"action": "s10_rate", "csrf": csrf, "period": name, "uid": uid, "i": str(i)}
                        for letter in letters:
                            form[f"score_{letter}"] = str(rng.randrange(3))
                            form[f"misleading_{letter}"] = "yes" if rng.random() < 0.1 else "no"
                        browser.post(f"{self.base}/memory", data=form)
                    rated += 1
                overview = browser.get(f"{self.base}/memory", params={"view": "sombra"})
                if total and "Ver la clave" not in overview.text:
                    return False, f"period {name}: no reveal offered after rating all"
                if total:
                    csrf = re.search(r'name="csrf" value="([^"]+)"', overview.text).group(1)
                    browser.post(f"{self.base}/memory", data={"action": "s10_reveal", "csrf": csrf, "period": name})
            overview = browser.get(f"{self.base}/memory", params={"view": "sombra"})
            shown = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", overview.text, re.S).group(1)))
        revealed = all("needs_memory" in shown["periods"][p]["review"] for p in ("1", "2")
                       if self.trial().data()["periods"][p]["entries"])
        return revealed and rated > 0, {"rated": rated, "gates_computed": sorted(shown["gates"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--model")
    parser.add_argument("--work")
    args = parser.parse_args()
    result = Dev(args).run()
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{result['passed']}/{result['of']} checks passed")
    sys.exit(0 if result["passed"] == result["of"] else 1)


if __name__ == "__main__":
    main()
