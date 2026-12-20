"""MAM-BETA-1 local pilot: the shadow beside a test memory on Enrique's PC (docs/MAM_BETA1_PILOT_2026-12-19.md).

    python observatory/mam_beta1_pilot.py serve --data DIR     # the MCP server (stdio) that a client starts
    python observatory/mam_beta1_pilot.py status --data DIR    # counts only, over every session so far

serve runs this checkout's infinito-mcp (its src/infinito3, never an installed package) on a test memory,
DIR/memory.db, with INFINITO_MAM_BETA1=shadow, without the vault and without OpenClaw. The shadow's provider is the
one Enrique authorized in the chat on 2026-12-19: llama3.1:8b through Ollama on this computer's loopback, its digest
pinned, at most 200 calls and 150,000 tokens a day over all sessions. Nothing leaves the PC.

The shadow keeps its states in RAM and every client session is its own process, so serve saves, whenever the shadow
changed (checked every 15 s) and at exit:
- DIR/aggregates/<run>.json: counts and timings only (no words, ids or quotes);
- DIR/cases/<run>.json: the tracked states with their messages, private words kept on the PC for Enrique's blind
  review (step 6 of the pilot).
Forgetting reaches the saved cases: when the test memory deletes memories, every saved case built from any of them
is removed before the delete returns, and each save drops the cases whose memories are gone.
DIR/ledger/<day>.jsonl has one line per model call (time and tokens), for the daily cap shared by all sessions.

Standard library only; the server needs the MCP SDK, as infinito-mcp does.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = "http://127.0.0.1:11434"
MODEL = "llama3.1:8b"
DIGEST = "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"
CALLS_PER_DAY = 200
TOKENS_PER_DAY = 150_000
# The adapter's settings: deterministic, JSON only (D's answers are JSON; without it llama3.1:8b wraps them in
# prose), a context window no prompt of D reaches, and the model kept loaded between the writes of a session.
OPTIONS = dict(temperature=0, seed=2320, num_ctx=8192)
KEEP_ALIVE = "30m"
# The protocol's budget is 2 s per decision. Enrique raised it to 30 s for this pilot only on 2026-12-19, after 2 of
# the first 7 extractions timed out while the model was loading (~10 s after it had been unloaded): those abstentions
# measured the PC, not D. The shadow works in the background, so the limit never delays a write.
SECONDS_PER_DECISION = 30.0
HTTP_SECONDS = 120.0  # longer than any decision may take, so a cold load completes
SAVE_EVERY = 15.0
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
CODE = ("src/infinito3/mam_beta1.py", "src/infinito3/mam_beta1_reader.py", "src/infinito3/mcp_server.py",
        "observatory/mam_beta1_pilot.py")


def _day(clock: Callable[[], float] = time.time) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(clock()))  # the shadow's own day (mam_beta1.Shadow._ask)


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


class Ledger:
    """The model calls of one day over every session: one JSON line per call, time and tokens only."""

    def __init__(self, folder: Path, calls: int = CALLS_PER_DAY, tokens: int = TOKENS_PER_DAY,
                 clock: Callable[[], float] = time.time):
        self.folder, self.calls, self.tokens, self.clock = Path(folder), calls, tokens, clock

    def today(self):
        day = _day(self.clock)
        calls = tokens = 0
        try:
            lines = (self.folder / f"{day}.jsonl").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            lines = []
        for line in lines:
            try:
                tokens += int(json.loads(line)["tokens"])
                calls += 1
            except (ValueError, KeyError, TypeError):
                continue
        return day, calls, tokens

    def room(self) -> bool:
        _, calls, tokens = self.today()
        return calls < self.calls and tokens < self.tokens

    def record(self, tokens: int) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(at=datetime.now().isoformat(timespec="seconds"), tokens=int(tokens)))
        with open(self.folder / f"{_day(self.clock)}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class OllamaProvider:
    """provider(prompt, cap, timeout) for mam_beta1.set_provider: the authorized local model, on loopback only."""

    def __init__(self, ledger: Ledger, url: str = OLLAMA, model: str = MODEL, digest: str = DIGEST,
                 opener: Callable = urllib.request.urlopen):
        if urlparse(url).hostname not in LOOPBACK:
            raise ValueError("the pilot's model must be on this computer's loopback")
        self.ledger, self.url, self.model, self.digest, self.opener = ledger, url.rstrip("/"), model, digest, opener
        self.checked = False

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with self.opener(request, timeout=HTTP_SECONDS) as response:
            return json.load(response)

    def check(self) -> None:
        """The model behind the name must be the authorized one."""
        if not self.checked:
            with self.opener(urllib.request.Request(self.url + "/api/tags"), timeout=HTTP_SECONDS) as response:
                models = json.load(response).get("models", [])
            found = next((m.get("digest") for m in models if m.get("name") == self.model), None)
            if found != self.digest:
                raise RuntimeError("model digest differs from the authorized one")
            self.checked = True

    def warm(self) -> None:
        """Load the model before the first write needs it; sends no text."""
        try:
            self.check()
            self._post("/api/generate", dict(model=self.model, keep_alive=KEEP_ALIVE))
        except Exception:
            pass

    def __call__(self, prompt: str, cap: int, timeout: float) -> dict:
        if not self.ledger.room():
            raise RuntimeError("daily cap reached")
        self.check()
        out = self._post("/api/chat", dict(model=self.model, messages=[dict(role="user", content=prompt)],
                                           stream=False, format="json", keep_alive=KEEP_ALIVE,
                                           options=dict(OPTIONS, num_predict=cap)))
        tokens = int(out.get("prompt_eval_count") or 0) + int(out.get("eval_count") or 0)
        self.ledger.record(tokens)
        whole = out.get("done_reason") == "stop" and tokens < OPTIONS["num_ctx"]
        return dict(text=(out.get("message") or {}).get("content", ""), finish="stop" if whole else "length",
                    tokens=tokens)


class Saver:
    """Writes what the shadow holds for this run, and keeps every saved case in step with the memory's forgetting."""

    def __init__(self, data: Path, shadow, store, run: str, meta: dict, scope: str = "local"):
        self.data, self.shadow, self.store, self.run, self.meta, self.scope = Path(data), shadow, store, run, meta, scope
        self.lock = threading.Lock()
        self.last = None
        self.stopping = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def prune(self, gone: Iterable[str] = ()) -> None:
        """Remove every saved case built from a memory that is gone (deleted from the store, or in gone)."""
        gone = set(gone)
        with self.lock:
            for path in sorted((self.data / "cases").glob("*.json")):
                try:
                    cases = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                kept = [c for c in cases if not gone & set(c["sources"])
                        and all(self.store.get(i) is not None for i in c["sources"])]
                if len(kept) != len(cases):
                    if kept:
                        _write(path, kept)
                    else:
                        path.unlink()

    def save(self, force: bool = False) -> bool:
        with self.lock:
            report = self.shadow.aggregate()
            if not force and report == self.last:
                return False
            cases = self.shadow.cases(self.scope)
            _write(self.data / "aggregates" / f"{self.run}.json",
                   dict(self.meta, saved=datetime.now().isoformat(timespec="seconds"), aggregate=report))
            if cases:
                _write(self.data / "cases" / f"{self.run}.json", cases)
            elif (self.data / "cases" / f"{self.run}.json").exists():
                (self.data / "cases" / f"{self.run}.json").unlink()
            self.last = report
        self.prune()
        return True

    def watch(self, memory) -> None:
        """Chain on the store's on_purge, after the shadow's own: the saved cases go before the delete returns."""
        previous = getattr(memory.store, "on_purge", None)

        def on_purge(memory_ids, previous=previous):
            if previous is not None:
                previous(memory_ids)
            self.prune(memory_ids)

        memory.store.on_purge = on_purge

    def start(self) -> None:
        def loop():
            while not self.stopping.wait(SAVE_EVERY):
                try:
                    self.save()
                except Exception:
                    pass

        self.thread = threading.Thread(target=loop, name="infinito-mam-beta1-pilot", daemon=True)
        self.thread.start()

    def close(self, drain_seconds: float = 20.0) -> None:
        if self.stopping.is_set():
            return
        self.stopping.set()
        try:
            self.shadow.drain(drain_seconds)
            self.save(force=True)
        except Exception:
            pass


def fingerprint(root: Path = ROOT) -> dict:
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in CODE}


def prepare(data: Path, environ=os.environ, modules=sys.modules, path=sys.path) -> Path:
    """Point this process at this checkout's code and the test memory; the vault and OpenClaw stay out."""
    data.mkdir(parents=True, exist_ok=True)
    src = ROOT / "src"
    if str(src) not in path:
        path.insert(0, str(src))
    modules["pykeepass"] = None  # the vault's import fails, so mcp_server.main serves no vault tools
    environ.update(INFINITO_LOCAL_MEMORY="on", INFINITO_MEMORY_DB=str(data / "memory.db"), INFINITO_MAM_BETA1="shadow")
    for name in ("INFINITO_OPENCLAW", "INFINITO_MAM_BETA1_ACCOUNTS"):
        environ.pop(name, None)
    return src


def install_shadow(module, provider, ledger: Ledger):
    """The process's shadow with the pilot's budgets: the protocol's, except SECONDS_PER_DECISION. Its day budget
    starts from what earlier sessions spent today."""
    with module._GUARD:
        if module._SHADOW is not None:
            raise RuntimeError("the shadow already exists in this process")
        shadow = module.Shadow(budgets=module.Budgets(seconds_per_decision=SECONDS_PER_DECISION), provider=provider)
        shadow._day = ledger.today()
        module._SHADOW = shadow
    atexit.register(shadow.stop)  # as mam_beta1.shadow() does
    return shadow


def serve(data: Path) -> None:
    src = prepare(data)
    import infinito3

    if not Path(infinito3.__file__).resolve().is_relative_to(src.resolve()):
        raise SystemExit("the pilot must run this checkout's src/infinito3")
    from infinito3 import mam_beta1, mcp_server

    ledger = Ledger(data / "ledger")
    provider = OllamaProvider(ledger)
    shadow = install_shadow(mam_beta1, provider, ledger)
    started = datetime.now()
    run = f"{started:%Y%m%dT%H%M%S}-{os.getpid()}"
    meta = dict(run=run, started=started.isoformat(timespec="seconds"), model=MODEL, digest=DIGEST,
                options=dict(OPTIONS, format="json", keep_alive=KEEP_ALIVE), budgets=dict(
                    calls_per_day=CALLS_PER_DAY, tokens_per_day=TOKENS_PER_DAY,
                    seconds_per_decision=shadow.budgets.seconds_per_decision), code=fingerprint())
    savers = []
    original = mam_beta1.attach

    def attach(memory, scope):
        tap = original(memory, scope)
        if tap is not None:
            saver = Saver(data, shadow, memory.store, run, meta, scope)
            saver.watch(memory)
            saver.prune()
            saver.start()
            savers.append(saver)
            atexit.register(saver.close)  # runs before the shadow's own stop, registered earlier
            threading.Thread(target=provider.warm, daemon=True).start()
        return tap

    mam_beta1.attach = attach
    try:
        mcp_server.main()
    finally:
        for saver in savers:
            saver.close()


def status(data: Path) -> dict:
    """Counts only, over every saved run: what the gates of the protocol need."""
    counts, routes, provenance = Counter(), Counter(), Counter()
    runs = runs_tried = runs_valid = 0
    tap_p95 = []
    for path in sorted((data / "aggregates").glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))["aggregate"]
        runs += 1
        counts.update(report["counts"])
        routes.update(report["routes"])
        provenance.update(report["provenance"])
        runs_tried += report["counts"].get("extraction_attempts", 0) > 0
        runs_valid += report["counts"].get("extraction_valid", 0) > 0
        if report["tap_ms"]["p95"] is not None:
            tap_p95.append(report["tap_ms"]["p95"])
    days = {}
    for path in sorted((data / "ledger").glob("*.jsonl")):
        calls = tokens = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                tokens += int(json.loads(line)["tokens"])
                calls += 1
            except (ValueError, KeyError, TypeError):
                continue
        days[path.stem] = dict(calls=calls, tokens=tokens)
    cases = sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in (data / "cases").glob("*.json"))
    return dict(runs=runs, runs_with_extraction=runs_tried, runs_with_valid_extraction=runs_valid,
                states_opened=counts.get("states_opened", 0), cases_saved=cases,
                insufficient_evidence=counts.get("states_opened", 0) < 30,
                stop_rule_extraction_under_5pct=runs_tried > 0 and runs_valid / runs_tried < 0.05,
                tap_p95_ms_max=max(tap_p95) if tap_p95 else None, model_calls=days,
                counts=dict(sorted(counts.items())), routes=dict(sorted(routes.items())),
                provenance=dict(sorted(provenance.items())))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("serve", "status"))
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "serve":
        serve(args.data.resolve())  # stdout is the MCP channel: nothing else may print there
        return 0
    print(json.dumps(status(args.data.resolve()), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
