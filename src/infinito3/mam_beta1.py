"""MAM-BETA-1: S1.16-D in shadow mode beside the memory (docs/MAM_BETA1_PROTOCOL_2026-12-19.md). Off by default.

Only with INFINITO_MAM_BETA1=shadow, and on the server only for the accounts in INFINITO_MAM_BETA1_ACCOUNTS (an
opt-in list, comma separated; empty: none). Then each new memory that AgentMemory.remember writes, after every filter
it already applies, is copied into a bounded queue that one background thread reads in arrival order. That thread
feeds the copies to the isolated S1.16-D reader (mam_beta1_reader.py), session by session, and keeps what D decides
in this process's memory only.

Nothing any tool answers, ranks, stores, supersedes or deletes changes, and no tool shows what the shadow keeps. A
full queue drops the copy; a failure is counted, never raised. Nothing is written to disk or to a log, and nothing
leaves the process: the only model is a provider an operator sets in process (set_provider). Without one, every
step that needs a model is an abstention, and that is what the beta records. Sending private memories to a third
party needs the person's explicit authorization.

Forgetting: when the store deletes memories, every shadow state built from any of them is dropped before the delete
returns; removing an account drops its scope; switching the flag off drops everything. Everything also expires
after 24 hours.

aggregate() gives counts and timings only, never words, ids or queries. cases() gives the tracked states in process,
for a local review by the person whose memory it is.

Standard library only.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import mam_beta1_reader as reader

FLAG = "INFINITO_MAM_BETA1"
ON = "shadow"
ACCOUNTS = "INFINITO_MAM_BETA1_ACCOUNTS"
LOCAL = "local"
# Memories that are not someone's words to an agent: a photo, what a device observed, a person tag.
EXCLUDED_METADATA = ("photo", "origin", "event", "device_observation", "people_schema")


def enabled() -> bool:
    return os.environ.get(FLAG, "").strip().lower() == ON


def allowed_accounts() -> frozenset:
    raw = os.environ.get(ACCOUNTS, "")
    return frozenset(name.strip().lower() for name in raw.split(",") if name.strip())


def allowed(scope: str) -> bool:
    """The local memory of the computer the flag is set on, or an account that opted in."""
    return scope == LOCAL or (isinstance(scope, str) and scope.lower() in allowed_accounts())


@dataclass(frozen=True)
class Budgets:
    queue_items: int = 256
    turns_per_state: int = 8
    open_states_per_session: int = 4
    sessions_per_scope: int = 64
    messages_per_session: int = 64
    calls_per_day: int = 200
    tokens_per_day: int = 150_000
    seconds_per_decision: float = 2.0
    ttl_seconds: float = 24 * 3600.0
    session_gap_seconds: float = 30 * 60.0
    timings_kept: int = 10_000


class Abstain(Exception):
    """No decision: no provider, a budget reached, a timeout or a provider failure. reason is one word."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# A provider answers one prompt: provider(prompt, cap_tokens, timeout_seconds) -> {"text", "finish", "tokens"}.
Provider = Callable[[str, int, float], dict]


@dataclass(eq=False)
class _Track:
    """One tracked detail: D's state, and the memory each message of its history came from."""

    state: dict
    sources: List[str]
    opened: float


@dataclass(eq=False)
class _Session:
    key: Tuple[str, str]
    started: float
    last: float
    messages: "OrderedDict[str, str]" = field(default_factory=OrderedDict)
    tracks: List[_Track] = field(default_factory=list)
    closed: List[_Track] = field(default_factory=list)


@dataclass
class _Scope:
    sessions: List[_Session] = field(default_factory=list)
    generation: int = 0
    forgotten: set = field(default_factory=set)


def _p(values: Sequence[float], share: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(share * len(ordered)))], 3)


class Shadow:
    """The process's shadow: one queue, one worker thread and the states, by scope (an account, or local)."""

    def __init__(self, budgets: Budgets = Budgets(), provider: Optional[Provider] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.budgets = budgets
        self.provider = provider
        self.clock = clock
        self._queue: "queue.Queue" = queue.Queue(maxsize=budgets.queue_items)
        self._lock = threading.RLock()
        self._scopes: Dict[str, _Scope] = {}
        self._stats: Counter = Counter()
        self._tap_ms: deque = deque(maxlen=budgets.timings_kept)
        self._work_ms: deque = deque(maxlen=budgets.timings_kept)
        self._day = (time.strftime("%Y-%m-%d"), 0, 0)  # (day, calls, tokens)
        self._router = reader.Router()
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    # --- the request path: cheap, never raises ---------------------------------------------------------------------

    def observe(self, scope: str, records: Iterable, started: datetime) -> None:
        """Copy the memories a remember call has just written into the queue. started is when that call began (UTC,
        naive, as the store dates memories): an older record was only reinforced and is not a new write."""
        begin = time.perf_counter()
        try:
            for record in records:
                if record is None:
                    continue
                metadata = record.metadata or {}
                reason = next((name for name in EXCLUDED_METADATA if metadata.get(name)), None)
                if reason is None and record.created_at < started:
                    reason = "reinforced"
                if reason:
                    self._count("excluded_" + reason)
                    continue
                item = (scope, record.id, record.content, str(metadata.get("author") or LOCAL),
                        str(metadata.get("project") or "").strip().casefold())
                try:
                    self._queue.put_nowait(item)
                    self._count("observed")
                except queue.Full:
                    self._count("dropped_queue_full")
            self._start()
        except Exception:  # the shadow must never change what remember answers
            self._count("errors_tap")
        finally:
            self._tap_ms.append((time.perf_counter() - begin) * 1000)

    def forget(self, scope: str, memory_ids: Sequence[str]) -> None:
        """Drop every state built from any of these memories, before the store's delete returns."""
        try:
            doomed = set(memory_ids)
            with self._lock:
                found = self._scopes.get(scope)
                if found is None:
                    return
                found.generation += 1
                found.forgotten |= doomed
                for session in found.sessions:
                    before = len(session.tracks) + len(session.closed)
                    session.tracks = [t for t in session.tracks if not doomed & set(t.sources)]
                    session.closed = [t for t in session.closed if not doomed & set(t.sources)]
                    self._stats["states_forgotten"] += before - len(session.tracks) - len(session.closed)
                    for memory_id in doomed & set(session.messages):
                        del session.messages[memory_id]
                found.sessions = [s for s in found.sessions if s.messages]
        except Exception:
            self._count("errors_forget")

    def purge_scope(self, scope: str) -> None:
        with self._lock:
            if self._scopes.pop(scope, None) is not None:
                self._stats["scopes_purged"] += 1

    def purge_all(self) -> None:
        with self._lock:
            self._scopes.clear()
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    # --- the worker -----------------------------------------------------------------------------------------------

    def _start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            with self._lock:
                if self._thread is None or not self._thread.is_alive():
                    self._stopping.clear()
                    self._thread = threading.Thread(target=self._run, name="infinito-mam-beta1", daemon=True)
                    self._thread.start()

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                self._expire()
                continue
            begin = time.perf_counter()
            try:
                if enabled():
                    self._process(*item)
                else:
                    self.purge_all()
            except Exception:
                self._count("errors_worker")
            finally:
                self._work_ms.append((time.perf_counter() - begin) * 1000)
                self._queue.task_done()
            self._expire()

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait until every queued copy is processed (tests and the comparison run)."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.005)
        return True

    def stop(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.purge_all()

    def _expire(self) -> None:
        now = self.clock()
        with self._lock:
            for name, found in list(self._scopes.items()):
                kept = [s for s in found.sessions if now - s.last < self.budgets.ttl_seconds]
                self._stats["sessions_expired"] += len(found.sessions) - len(kept)
                found.sessions = kept
                if not kept:
                    del self._scopes[name]

    def _session(self, scope: str, author: str, project: str, now: float) -> _Session:
        found = self._scopes.setdefault(scope, _Scope())
        key = (author, project)
        for session in reversed(found.sessions):
            if session.key == key:
                if now - session.last < self.budgets.session_gap_seconds:
                    return session
                break
        session = _Session(key=key, started=now, last=now)
        found.sessions.append(session)
        self._stats["sessions_opened"] += 1
        if len(found.sessions) > self.budgets.sessions_per_scope:
            found.sessions.pop(0)
            self._stats["sessions_evicted"] += 1
        return session

    def _ask(self, prompt: str, cap: int) -> dict:
        """One model answer within the budgets, or Abstain."""
        if self.provider is None:
            raise Abstain("no_provider")
        day, calls, tokens = self._day
        today = time.strftime("%Y-%m-%d")
        if today != day:
            day, calls, tokens = today, 0, 0
        if calls >= self.budgets.calls_per_day:
            raise Abstain("budget_calls")
        if tokens >= self.budgets.tokens_per_day:
            raise Abstain("budget_tokens")
        begin = time.monotonic()
        try:
            answer = self.provider(prompt, cap, self.budgets.seconds_per_decision)
        except Exception:
            self._day = (day, calls + 1, tokens)
            raise Abstain("provider_error")
        spent = int(answer.get("tokens") or 0) if isinstance(answer, dict) else 0
        self._day = (day, calls + 1, tokens + spent)
        with self._lock:
            self._stats["calls"] += 1
            self._stats["tokens"] += spent
        if time.monotonic() - begin > self.budgets.seconds_per_decision:
            raise Abstain("timeout")
        if not isinstance(answer, dict) or not {"text", "finish"} <= set(answer):
            raise Abstain("provider_error")
        return answer

    def _process(self, scope: str, memory_id: str, text: str, author: str, project: str) -> None:
        now = self.clock()
        with self._lock:
            found = self._scopes.get(scope)
            if found is not None and memory_id in found.forgotten:
                self._stats["skipped_forgotten"] += 1
                return
            session = self._session(scope, author, project, now)
            session.last = now
            session.messages[memory_id] = text
            while len(session.messages) > self.budgets.messages_per_session:
                session.messages.popitem(last=False)
            generation = self._scopes[scope].generation
            work = [(t, json.loads(json.dumps(t.state))) for t in session.tracks]
            room = len(session.tracks) < self.budgets.open_states_per_session
        # The model may be slow: decide outside the lock, keep the result only if nothing was forgotten meanwhile.
        results = [(track, *self._step(copy, text)) for track, copy in work]
        opened = self._open(text) if room else None
        if not room:
            self._count("extraction_skipped_states_full")
        with self._lock:
            current = self._scopes.get(scope)
            if current is None or session not in current.sessions:
                self._stats["discarded_after_forget"] += 1
                return
            if current.generation != generation and (memory_id in current.forgotten):
                self._stats["discarded_after_forget"] += 1
                return
            for track, state in results:
                if track not in session.tracks:
                    continue
                track.state = state
                track.sources.append(memory_id)
                if len(track.sources) >= self.budgets.turns_per_state:
                    session.tracks.remove(track)
                    session.closed.append(track)
            if opened is not None:
                session.tracks.append(_Track(state=opened, sources=[memory_id], opened=now))
                self._stats["states_opened"] += 1

    def _step(self, state: dict, text: str):
        """One message for one tracked state; an abstention keeps the message as history and changes nothing else."""
        abstained = {}

        def ask(prompt):
            try:
                return self._ask(prompt, reader.DECISION_CAP)
            except Abstain as why:
                abstained["reason"] = why.reason
                raise

        before = state.get("proof")
        try:
            state, proof, invalid = reader.step(self._router, state, text, ask)
        except Abstain:
            state.setdefault("journal", []).append(dict(action="abstain", reason=abstained["reason"],
                                                        candidates=list(state.get("pending", [])), active=before))
            state["proof"], state["current"] = before, before["event"] if before else None
            self._count("abstain_" + abstained["reason"])
            return (json.loads(json.dumps(state)),)
        self._count("steps")
        if invalid:
            self._count("invalid_output")
        entry = (state.get("journal") or [{}])[-1]
        self._count("action_" + str(entry.get("action")))
        if entry.get("route") == "direct":
            self._count("route_direct")
        return (state,)

    def _open(self, text: str) -> Optional[dict]:
        """A new tracked state if the extraction finds an inventory and a detail in this message; its turn 0 is it."""
        self._count("extraction_attempts")
        try:
            answer = self._ask(reader.EXTRACT + text, reader.EXTRACT_CAP)
        except Abstain as why:
            self._count("extraction_abstain_" + why.reason)
            return None
        try:
            state = reader.extract(text, answer)
        except ValueError as error:
            self._count("extraction_rejected_" + str(error).replace(" ", "_")[:40])
            return None
        self._count("extraction_valid")
        state, = self._step(state, text)
        return state

    # --- what can be read ------------------------------------------------------------------------------------------

    def _count(self, name: str) -> None:
        with self._lock:
            self._stats[name] += 1

    def aggregate(self) -> dict:
        """Counts and timings only: no words, ids, queries or quotes."""
        routes = {}
        for _ in range(10):  # the worker counts routes outside the lock: copy again if it changed meanwhile
            try:
                routes = dict(sorted(self._router.routes.items()))
                break
            except RuntimeError:
                continue
        with self._lock:
            states = [t for f in self._scopes.values() for s in f.sessions for t in s.tracks + s.closed]
            stats = dict(sorted(self._stats.items()))
            scopes = len(self._scopes)
            sessions = sum(len(f.sessions) for f in self._scopes.values())
        provenance = Counter(_provenance(t) for t in states)
        return dict(counts=stats, routes=routes, scopes=scopes, sessions=sessions, states=len(states),
                    provenance=dict(provenance), queue=self._queue.qsize(),
                    tap_ms=dict(p50=_p(self._tap_ms, 0.5), p95=_p(self._tap_ms, 0.95), n=len(self._tap_ms)),
                    worker_ms=dict(p50=_p(self._work_ms, 0.5), p95=_p(self._work_ms, 0.95), n=len(self._work_ms)))

    def cases(self, scope: str) -> List[dict]:
        """The tracked states of one scope with their messages, in process, for the person's own blind review."""
        with self._lock:
            found = self._scopes.get(scope)
            if found is None:
                return []
            out = []
            for session in found.sessions:
                for track in session.tracks + session.closed:
                    out.append(dict(messages=[session.messages.get(i) for i in track.sources],
                                    sources=list(track.sources), state=json.loads(json.dumps(track.state))))
            return out


def _provenance(track: _Track) -> str:
    """ok when the active proof and every pending candidate point at words of the message they cite."""
    state = track.state
    history = state.get("history", [])
    for proof in [state.get("proof"), *state.get("pending", [])]:
        if proof and not reader.anchored(history, proof):
            return "broken"
    return "ok"


class Tap:
    """What an AgentMemory holds when the shadow is on for its scope."""

    def __init__(self, shadow: Shadow, scope: str):
        self.shadow = shadow
        self.scope = scope

    def observe(self, records: Iterable, started: datetime) -> None:
        try:
            if enabled():
                self.shadow.observe(self.scope, records, started)
            else:
                self.shadow.purge_all()
        except Exception:  # never in the way of a write
            pass

    def forget(self, memory_ids: Sequence[str]) -> None:
        self.shadow.forget(self.scope, memory_ids)


_SHADOW: Optional[Shadow] = None
_GUARD = threading.Lock()


def shadow() -> Shadow:
    global _SHADOW
    with _GUARD:
        if _SHADOW is None:
            _SHADOW = Shadow()
            atexit.register(_SHADOW.stop)
        return _SHADOW


def set_provider(provider: Optional[Provider]) -> None:
    """An operator's step, in process: the model the shadow may ask. None (the default) abstains."""
    shadow().provider = provider


def attach(memory, scope: str) -> Optional[Tap]:
    """Turn the shadow on for this AgentMemory if the flag is on and the scope opted in; otherwise do nothing."""
    if not enabled() or not allowed(scope):
        return None
    tap = Tap(shadow(), scope)
    memory.shadow = tap
    previous = getattr(memory.store, "on_purge", None)

    def on_purge(memory_ids, previous=previous):
        if previous is not None:
            previous(memory_ids)
        tap.forget(memory_ids)

    memory.store.on_purge = on_purge
    return tap


def purge_scope(scope: str) -> None:
    """An account and its memory are gone: so is its shadow. Does nothing if the shadow never started."""
    if _SHADOW is not None:
        _SHADOW.purge_scope(scope)
