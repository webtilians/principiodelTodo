"""S10, phase 3 of #365: C8 in shadow beside the hook, on opted-in accounts (docs/ADAPTIVE_CONTEXT_S10_PROTOCOL.md).

Off by default. Only with INFINITO_ADAPTIVE_SHADOW=on, and only for the signed-in accounts named in
INFINITO_ADAPTIVE_SHADOW_ACCOUNTS (comma separated; empty: none). remote.py attaches it to the accounts' own
SealedMemories only: never Teams spaces, private addresses, workers, device-only routes or the local memory.

INFINITO_ADAPTIVE_SHADOW_PERIOD says what the trial does:
- "1", period 1: the shadow collects; every tool text and accepted kind is master's.
- "2", period 2: the shadow collects; for the opted-in accounts, remember's and remember_many's descriptions and the
  instructions' line on remember ask for a kind and a project on every memory about work, status included (TEXTS,
  INSTRUCTION_LINE), and remember accepts kind status.
- "end": the trial's last step. Nothing is collected, the texts are master's, and the account's cache is no longer
  written; the review page offers to delete the trial's file and drop the cache from the memory's image.
- anything else (between periods, such as "review"): nothing is collected, the texts are master's, and the periods
  that have ended can be reviewed.

On each recall call that the hook (infinito-remote context, remote_client.py) makes for an opted-in account, inside the
same SealedMemories.use as the answer and after the answer is built, the shadow reads M's memories from that answer and
computes two more arms on the same open store: C8 (adaptive_context.select with the status view and short ids, counted
in characters, at the room the hook leaves for memories) and R (every active memory by the ranker's cosine, packed the
same way). It records counts and timings. A reservoir of RESERVOIR calls per period, among those whose three memory sets
differ, keeps the query and each arm's ids for the person's blind review on their memory page (/memory?view=sombra).

All of it is in adaptive_trial.sealed, in the account's folder, sealed with the account's key: no query, memory word, id
or project name goes anywhere else, and backups do not copy it (remote_backup.PERSON_FILES does not name it). A query
the secret filter refuses is never kept. Forgetting a memory drops every review entry that lists it before the forget
answers; removing the account removes its folder, and the file with it. Nothing any tool answers changes in period 1,
and a failure inside the shadow is counted by its type name, never raised.

Standard library only; numpy only where the ranker already needs it.
"""
from __future__ import annotations

import html
import json
import math
import os
import random
import re
import secrets
import threading
import time
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from . import adaptive_context
from .mcp_server import BY_THE_USER, INSTRUCTIONS, KINDS, STATUS_KIND, _day
from .remote_client import CONTEXT_HEADER, HOOK_CHARS, HOOK_MEMORIES, HOOK_PENDING, PENDING_HEADER, QUERY_CHARS

FLAG = "INFINITO_ADAPTIVE_SHADOW"
ACCOUNTS = "INFINITO_ADAPTIVE_SHADOW_ACCOUNTS"
PERIOD = "INFINITO_ADAPTIVE_SHADOW_PERIOD"
COLLECTING = ("1", "2")
ENDING = "end"
FILE = "adaptive_trial.sealed"
MAGIC = b"ADT1"
# The hook's calls (remote_client.py): its app registers as "INFINITO on <computer>"; on a session's first message it
# also asks for what was left pending, right after the message's own call.
HOOK_APP = "INFINITO on "
PENDING_QUERY, PENDING_KIND = "pending work", "pending"
JOIN_SECONDS = 10.0
# C8's packet starts as the hook's does; the room is what the hook leaves after the person's guidelines.
PREFIX = CONTEXT_HEADER + "\n"
RESERVOIR = 60
EXPIRY = timedelta(days=30)
ROWS_KEPT = 3000
TIMES_KEPT = 3000
ARMS = ("M", "C8", "R")
LETTERS = "ABC"
# Memories that are not someone's words to an agent: a photo, what a device observed, a person tag (as MAM-BETA-1).
EXCLUDED_METADATA = ("photo", "origin", "event", "device_observation", "people_schema")
# One message call, as numbers only: what the aggregates are made of.
ROW = ("seq", "t", "resolved", "first", "m", "c8", "r", "m_chars", "c8_chars", "r_chars", "c8m", "c8r", "mr", "equal",
       "c8_ms", "r_ms", "shadow_ms", "load_ms", "answer_ms", "hits", "misses", "memories")
COUNTS = ("message", "pending", "joined", "eligible", "refused_queries", "dropped_forget", "dropped_expiry",
          "unavailable")

# Period 2's texts, verbatim from the protocol.
TEXTS = {
    "remember": (
        "Store one durable fact, preference or decision about the user, in their own words. For work, always give kind "
        "(fact, decision, agreement, pending, proposal, assumption, to_verify or status) and project (the client or "
        "project), and also source (where it came from, such as 'email from Ana') and date (YYYY-MM-DD, when it was "
        "said, if not today). status is where a project stands now, its phase or its state: when that changes, "
        "remember the new status; the newest is the current one, and older ones stay as history. Emails and phone "
        "numbers are kept. Secrets are refused here: they go in the user's vault (vault_add, if you have it). Questions "
        "and forget requests are refused too. The answer names earlier memories it may disagree with."),
    "remember_many": (
        "Store several memories in one call, such as everything a meeting, an email or a document established: its "
        "facts, decisions, agreements, pending items and where each project now stands. Each statement must make sense "
        "alone. For work, always give kind and project, once for all of them or per item, and also source and date."),
}
INSTRUCTION_LINE = (
    "- Call remember for durable facts, preferences and decisions, in the user's words, one per call. For work, always "
    "give kind (fact, decision, agreement, pending, proposal, assumption, to_verify, status) and project, and also "
    "source and date; a meeting, email or document goes in one remember_many. When a project's phase or state changes, "
    "remember its new status (kind status). When something pending is done, forget it and remember what happened.")
MASTER_LINE = next(line for line in INSTRUCTIONS.split("\n") if line.startswith("- Call remember for durable facts"))

_ANSWER_ID = re.compile(r"^\[([^\]\s]+)\] \(", re.MULTILINE)
# The latest message call of each (account, OAuth client), for its pending call: in this process only, for seconds.
_RECENT: Dict[Tuple[str, str], tuple] = {}
_RECENT_LOCK = threading.Lock()
# How long each account's last write of the file took, added to the next write's record.
_LAST_WRITE: Dict[str, float] = {}


def enabled() -> bool:
    return os.environ.get(FLAG, "").strip().lower() == "on"


def allowed_accounts() -> frozenset:
    return frozenset(name.strip().lower() for name in os.environ.get(ACCOUNTS, "").split(",") if name.strip())


def opted_in(account) -> bool:
    return enabled() and isinstance(account, str) and account.lower() in allowed_accounts()


def period() -> Optional[str]:
    """The period being collected, or None between periods."""
    value = os.environ.get(PERIOD, "").strip()
    return value if value in COLLECTING else None


def ending() -> bool:
    return os.environ.get(PERIOD, "").strip() == ENDING


def status_on(account) -> bool:
    """Period 2 for this account: its texts ask for kind and project, and remember accepts status."""
    return opted_in(account) and period() == "2"


def accepted_kinds(account) -> Optional[Tuple[str, ...]]:
    """What AgentMemory accepts for this account; None is master's (mcp_server._accepted_kinds)."""
    return KINDS + (STATUS_KIND,) if status_on(account) else None


def instructions_for(account, text: str) -> str:
    """The instructions this account's apps receive (and its memory page shows)."""
    return text.replace(MASTER_LINE, INSTRUCTION_LINE) if status_on(account) else text


def hook_call(app, query, limit, project, kind, max_chars) -> Optional[str]:
    """"message" or "pending" when a recall call is the hook's, by its app and its arguments; None otherwise."""
    if not isinstance(app, str) or not app.startswith(HOOK_APP) or project or max_chars:
        return None
    if kind is None and limit == HOOK_MEMORIES and query:
        return "message"
    if kind == PENDING_KIND and limit == HOOK_PENDING and query == PENDING_QUERY:
        return "pending"
    return None


def room(guidelines: str) -> int:
    """The characters the hook leaves for memories: HOOK_CHARS less the guidelines block and its separator."""
    return HOOK_CHARS - (len(guidelines) + 2 if guidelines else 0)


@dataclass(frozen=True)
class Call:
    which: str  # "message" or "pending"
    query: str
    client: str  # the OAuth client: a pending call joins the message call of the same one
    room: int


class TextsFor:
    """MCP middleware: in period 2, an opted-in account's apps get period 2's instructions (initialize) and
    descriptions (tools/list). Everyone else gets master's, untouched."""

    async def __call__(self, ctx, call_next):
        result = await call_next(ctx)
        if ctx.method not in ("initialize", "tools/list"):
            return result
        state = (getattr(ctx.request, "scope", None) or {}).get("state") or {}
        if state.get("infinito_memories") != "accounts" or not status_on(state.get("infinito_person")):
            return result
        account = state["infinito_person"]
        if ctx.method == "initialize":
            if isinstance(result, dict) and isinstance(result.get("instructions"), str):
                return {**result, "instructions": instructions_for(account, result["instructions"])}
            if isinstance(getattr(result, "instructions", None), str):
                return result.model_copy(update={"instructions": instructions_for(account, result.instructions)})
            return result
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return {**result, "tools": [{**t, "description": TEXTS[t["name"]]} if t.get("name") in TEXTS else t
                                        for t in result["tools"]]}
        if isinstance(getattr(result, "tools", None), list):
            return result.model_copy(update={"tools": [t.model_copy(update={"description": TEXTS[t.name]})
                                                       if t.name in TEXTS else t for t in result.tools]})
        return result


def _now() -> str:
    """UTC without a zone, as the store keeps created_at."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def _keep(values: list, value, most: int) -> None:
    values.append(value)
    del values[:-most]


def _quantile(values: Sequence[float], share: float) -> Optional[float]:
    """Nearest rank."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    return round(ordered[max(0, math.ceil(share * len(ordered)) - 1)], 3)


def _spread(values: Sequence[float]) -> dict:
    return {"n": len(values), "p50": _quantile(values, 0.5), "p95": _quantile(values, 0.95)}


def _answer_ids(answer: str) -> List[str]:
    """The memories in a recall answer, in its order: every line that starts with its id (mcp_server._line), the
    memories its associations join included."""
    return list(dict.fromkeys(_ANSWER_ID.findall(answer or "")))


def _secret(text: str) -> bool:
    from .safety import SensitiveInformationFilter
    from .types import SafetyLevel

    return SensitiveInformationFilter().inspect(text).level == SafetyLevel.FORBIDDEN


def _cache_counts(store, ranker, memories) -> Tuple[int, int]:
    """How many of these memories have a usable cached vector, and how many not. Reads only."""
    model = adaptive_context.fingerprint(ranker.folder)
    with store._lock:
        if not adaptive_context._has_table(store._conn):
            return 0, len(memories)
        kept = {row[0]: (row[1], row[2]) for row in
                store._conn.execute(f"SELECT memory_id, model, content_sha256 FROM {adaptive_context.TABLE}")}
    hits = sum(kept.get(r.id) == (model, adaptive_context._digest(r.content)) for r in memories)
    return hits, len(memories) - hits


def rag(store, ranker, query: str, *, budget: int, prefix: str = PREFIX) -> Tuple[List[str], int]:
    """R: every active memory in order of the ranker's cosine to the query (ties by id), packed by C8's packer within
    budget characters, prefix included, and rendered as C8 renders, with short ids. Returns the ids packed, oldest
    first, and the characters. Reads only."""
    np = adaptive_context._numpy()
    found = store.all()
    short = adaptive_context._short_ids([r.id for r in found])
    written = {r.id: i for i, r in enumerate(found)}
    memories = sorted(found, key=lambda r: (_day(r), written[r.id], r.id))
    space = budget - len(prefix)
    if space <= 0:
        raise ValueError("query exceeds budget")
    if not memories:
        return [], len(prefix + adaptive_context.EMPTY)
    local: "OrderedDict[str, object]" = OrderedDict()
    asked = ranker.vector(query, local)
    rows = adaptive_context._cached(store, adaptive_context.fingerprint(ranker.folder),
                                    {r.id: adaptive_context._digest(r.content) for r in memories})
    vectors = []
    for record in memories:
        blob = rows.get(record.id)
        vectors.append(np.frombuffer(blob, dtype=np.float32) if blob is not None and len(blob) == asked.nbytes
                       else ranker.vector(record.content, local))
    scores = np.stack(vectors) @ asked
    order = sorted(range(len(memories)), key=lambda i: (-float(scores[i]), memories[i].id))
    shown = [(short[r.id], r.content) for r in memories]
    selected = adaptive_context._pack(shown, order, len, space)
    body = adaptive_context._render(shown, selected)
    return [memories[i].id for i in sorted(selected)], len(prefix + body)


def _new_period(now: str) -> dict:
    return {"start": now, "end": None, "reopened": [], "seed": secrets.token_hex(16), "seen": 0, "seq": 0,
            "entries": [], "rows": [], "counts": {**{name: 0 for name in COUNTS}, "errors": {}},
            "write_ms": [], "cache_ms": [], "review": None}


def tags(store, start: str, end: Optional[str]) -> dict:
    """Measurement A: the memories apps wrote between start and end, and how many carry a project, a kind and both.
    Counts and shares only: no words, ids or project names."""
    low = datetime.fromisoformat(start)
    high = datetime.fromisoformat(end) if end else datetime.now(timezone.utc).replace(tzinfo=None)
    included = []
    for record in store.all(include_inactive=True):
        author = record.metadata.get("author")
        if not (low <= record.created_at < high) or not author or author == BY_THE_USER:
            continue
        if any(record.metadata.get(name) for name in EXCLUDED_METADATA):
            continue
        included.append(record)
    weeks: Dict[Tuple[str, str], List[int]] = {}
    kinds: Counter = Counter()
    with_project = with_kind = both = 0
    for record in included:
        project = str(record.metadata.get("project") or "").strip()
        kind = str(record.metadata.get("kind") or "")
        kinds[kind or "none"] += 1
        with_project += bool(project)
        with_kind += bool(kind)
        both += bool(project and kind)
        if project:
            year, week, _ = record.created_at.isocalendar()
            counted = weeks.setdefault((f"{year}-W{week:02d}", project.casefold()), [0, 0])
            counted[0] += 1
            counted[1] |= kind == STATUS_KIND
    active = [counted for counted in weeks.values() if counted[0] >= 3]
    with store._lock:
        purged = store._conn.execute("SELECT COALESCE(SUM(purged_count), 0) FROM forget_log WHERE purged_at >= ? "
                                     "AND purged_at < ?", (low.isoformat(), high.isoformat())).fetchone()[0]
    n = len(included)

    def share(k: int, of: int) -> Optional[float]:
        return round(k / of, 4) if of else None

    return {"included": n, "with_project": share(with_project, n), "with_kind": share(with_kind, n),
            "with_both": share(both, n), "kinds": dict(sorted(kinds.items())),
            "active_project_weeks": len(active), "with_status": share(sum(c[1] for c in active), len(active)),
            "deleted_in_period": int(purged)}


def _tallies(per: dict) -> dict:
    """The blind review's counts, once the key is shown: wins, losses and ties per pair of arms, over the entries
    that need memory; regressions (M sí and C8 no); misleading packets per arm; C8 against M by how C8 resolved."""
    review = per["review"]
    pairs = {f"{x}_vs_{y}": Counter() for x, y in (("C8", "M"), ("C8", "R"), ("M", "R"))}
    by_resolution: Dict[str, Counter] = {}
    misleading: Counter = Counter()
    needs = not_needed = regressions = first = 0
    for entry in per["entries"]:
        answer = review["answers"].get(entry["uid"])
        if answer is None:
            continue
        if not answer["needs"]:
            not_needed += 1
            continue
        needs += 1
        first += bool(entry.get("first"))
        score, wrong = {}, {}
        for letter, arms in review["keys"][entry["uid"]].items():
            for arm in arms:
                score[arm] = answer["rates"][letter]["score"]
                wrong[arm] = answer["rates"][letter]["misleading"]
        for name in pairs:
            x, y = name.split("_vs_")
            pairs[name]["wins" if score[x] > score[y] else "losses" if score[x] < score[y] else "ties"] += 1
        stratum = by_resolution.setdefault(entry.get("resolved") or "none", Counter())
        stratum["wins" if score["C8"] > score["M"] else "losses" if score["C8"] < score["M"] else "ties"] += 1
        regressions += score["M"] == 2 and score["C8"] == 0
        for arm in ARMS:
            misleading[arm] += bool(wrong[arm])
    return {"needs_memory": needs, "not_needed": not_needed, "first_messages": first,
            **{name: {k: counted[k] for k in ("wins", "losses", "ties")} for name, counted in pairs.items()},
            "regressions": regressions, "misleading": {arm: misleading[arm] for arm in ARMS},
            "C8_vs_M_by_resolution": {k: {w: v[w] for w in ("wins", "losses", "ties")}
                                      for k, v in sorted(by_resolution.items())}}


def gates(periods: Dict[str, dict]) -> dict:
    """The protocol's evidence bars, from each period's summary (V1–V4 need both reviews; T1–T2 both tag counts)."""
    out: dict = {}
    reviews = {p: s.get("review") for p, s in periods.items()}
    if all(isinstance(reviews.get(p), dict) and "needs_memory" in reviews[p] for p in COLLECTING):
        one, two = reviews["1"], reviews["2"]
        enough = {p: reviews[p]["needs_memory"] >= 25 for p in COLLECTING}
        n = one["needs_memory"] + two["needs_memory"]

        def net(review, name):
            return review[name]["wins"] - review[name]["losses"]

        pooled_m = net(one, "C8_vs_M") + net(two, "C8_vs_M")
        pooled_r = net(one, "C8_vs_R") + net(two, "C8_vs_R")
        misleading_c8 = one["misleading"]["C8"] + two["misleading"]["C8"]
        misleading_m = one["misleading"]["M"] + two["misleading"]["M"]
        out.update({
            "N": n, "enough": enough,
            "V1": {"pooled_net": pooled_m, "bar": 0.2 * n, "per_period": [net(one, "C8_vs_M"), net(two, "C8_vs_M")],
                   "pass": pooled_m >= 0.2 * n and net(one, "C8_vs_M") >= 0 and net(two, "C8_vs_M") >= 0},
            "V2": {"pooled_net": pooled_r, "bar": 0.1 * n, "per_period": [net(one, "C8_vs_R"), net(two, "C8_vs_R")],
                   "pass": pooled_r >= 0.1 * n and net(one, "C8_vs_R") >= 0 and net(two, "C8_vs_R") >= 0},
            "V3": {"regressions": one["regressions"] + two["regressions"], "bar": 0.05 * n,
                   "pass": one["regressions"] + two["regressions"] <= 0.05 * n},
            "V4": {"C8": misleading_c8, "M": misleading_m, "bar": 0.05 * n,
                   "pass": misleading_c8 <= misleading_m and misleading_c8 <= 0.05 * n},
        })
    counted = {p: (periods.get(p) or {}).get("tags") for p in COLLECTING}
    if all(isinstance(counted[p], dict) for p in COLLECTING):
        one, two = counted["1"], counted["2"]
        out["enough_tags"] = {p: counted[p]["included"] >= 100 for p in COLLECTING}
        if one["with_both"] is not None and two["with_both"] is not None:
            rise = round(two["with_both"] - one["with_both"], 4)
            out["T1"] = {"rise": rise, "period_2": two["with_both"], "pass": rise >= 0.15 or two["with_both"] >= 0.9}
        if two["with_status"] is not None:
            out["T2"] = {"with_status": two["with_status"], "pass": two["with_status"] >= 0.5}
    return out


class Trial:
    """One opted-in account's trial, for one SealedMemories.use call: its file is read when first needed and written
    once, at the end of the call (after), while that call still holds the account's lock."""

    def __init__(self, folder, key: bytes, account: str, ranker):
        self.folder, self.key, self.account, self.ranker = Path(folder), key, account, ranker
        self.kinds = accepted_kinds(account)
        self._data: Optional[dict] = None
        self._dirty = False
        self._forgot = False
        self._wipe = False
        self._load_ms = 0.0
        self._cache_ms: List[float] = []
        self._ended = False

    # The file.

    def _read(self) -> dict:
        from .remote_accounts import _unseal

        path = self.folder / FILE
        if not path.exists():
            return {"version": 1, "current": None, "periods": {}, "backfill": None}
        blob = path.read_bytes()
        plain = _unseal(self.key, blob[len(MAGIC):], f"adaptive-trial:{self.account}") if blob.startswith(MAGIC) else None
        if plain is None:
            raise ValueError(f"{path} is not this memory's trial.")
        return json.loads(zlib.decompress(plain).decode("utf-8"))

    def _write(self) -> None:
        from .remote_accounts import _seal

        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.folder / (FILE + ".tmp")
        plain = zlib.compress(json.dumps(self._data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 6)
        temporary.write_bytes(MAGIC + _seal(self.key, plain, f"adaptive-trial:{self.account}"))
        os.chmod(temporary, 0o600)
        temporary.replace(self.folder / FILE)

    def data(self) -> dict:
        if self._data is None:
            start = time.perf_counter()
            self._data = self._read()
            self._load_ms = (time.perf_counter() - start) * 1000
            self._roll()
        return self._data

    def _roll(self) -> None:
        """A switch of period: the one that was being collected ends now; the new one starts, or starts again."""
        data, wanted, now = self._data, period(), _now()
        current = data.get("current")
        if current == wanted:
            return
        if current is not None and data["periods"].get(current):
            data["periods"][current]["end"] = now
        if wanted is not None:
            if wanted in data["periods"]:
                data["periods"][wanted]["end"] = None
                data["periods"][wanted]["reopened"].append(now)
            else:
                data["periods"][wanted] = _new_period(now)
        data["current"] = wanted
        self._dirty = True

    def _current(self) -> Optional[dict]:
        data = self.data()
        return data["periods"][data["current"]] if data["current"] else None

    def after(self) -> None:
        """At the end of the SealedMemories.use call: what changed is sealed into the file. If that fails after a
        forget, the file is removed, so that no entry outlives a memory it lists."""
        if self._ended:
            return
        try:
            if self._cache_ms and period() is not None:
                per = self._current()
                if per is not None:
                    for ms in self._cache_ms:
                        _keep(per["cache_ms"], ms, TIMES_KEPT)
                    self._dirty = True
            if self._wipe:
                raise RuntimeError("forget failed")
            if not self._dirty:
                return
            self._expire()
            per = self._current()
            if per is not None and self.account in _LAST_WRITE:
                _keep(per["write_ms"], _LAST_WRITE.pop(self.account), TIMES_KEPT)
            start = time.perf_counter()
            self._write()
            _LAST_WRITE[self.account] = round((time.perf_counter() - start) * 1000, 3)
        except Exception:  # the shadow never stops a request
            if self._forgot or self._wipe:
                try:
                    (self.folder / FILE).unlink()
                except OSError:
                    pass

    def _expire(self) -> None:
        limit = (datetime.now(timezone.utc).replace(tzinfo=None) - EXPIRY).isoformat(timespec="seconds")
        for per in self._data["periods"].values():
            kept = [entry for entry in per["entries"] if entry["t"] >= limit]
            if len(kept) != len(per["entries"]):
                per["counts"]["dropped_expiry"] += len(per["entries"]) - len(kept)
                self._drop(per, {entry["uid"] for entry in per["entries"]} - {entry["uid"] for entry in kept})

    @staticmethod
    def _drop(per: dict, uids: set) -> None:
        per["entries"] = [entry for entry in per["entries"] if entry["uid"] not in uids]
        if per["review"]:
            for uid in uids:
                per["review"]["keys"].pop(uid, None)
                per["review"]["answers"].pop(uid, None)

    # The memory.

    def attach(self, memory) -> None:
        """The account's cache (adaptive_context.attach, timed per write) and its forget, chained after any listener
        already there (MAM-BETA-1's)."""
        memory.adaptive = self
        store = memory.store
        writer = adaptive_context.attach(store, self.ranker) if self.ranker is not None and not ending() else None
        if writer is not None:
            def timed(connection, record, writer=writer):
                writer(connection, record)
                self._cache_ms.append(round(writer.last_ms, 3))

            store.on_insert = timed
        previous = store.on_purge

        def purged(memory_ids, previous=previous):
            try:
                self.forget(memory_ids)
            finally:
                if previous is not None:
                    previous(memory_ids)

        store.on_purge = purged

    def forget(self, memory_ids) -> None:
        """Every entry that lists a deleted memory, in any arm, goes: before the forget answers (after)."""
        try:
            gone = set(memory_ids)
            with _RECENT_LOCK:
                for key, recent in list(_RECENT.items()):
                    if key[0] == self.account and gone & (recent[4] | recent[5] | recent[6]):
                        _RECENT.pop(key, None)
            for per in self.data()["periods"].values():
                doomed = {entry["uid"] for entry in per["entries"]
                          if gone & {i for arm in ARMS for i in entry["arms"][arm]}}
                if doomed:
                    per["counts"]["dropped_forget"] += len(doomed)
                    self._drop(per, doomed)
                    self._dirty = self._forgot = True
        except Exception:
            self._wipe = True

    def end(self, memory) -> None:
        """The trial's last step, in a write: its file goes, and the meaning cache leaves the memory's image."""
        self._data, self._dirty = None, False
        with memory.store._lock:
            memory.store._conn.execute(f"DROP TABLE IF EXISTS {adaptive_context.TABLE}")
            memory.store._conn.commit()
        try:
            (self.folder / FILE).unlink()
        except FileNotFoundError:
            pass
        self._ended = True

    def backfill(self, memory) -> dict:
        """The operator's step at opt-in, from the review page in a write: every active memory's vector."""
        start = time.perf_counter()
        spent = adaptive_context.backfill(memory.store, self.ranker)
        done = {"t": _now(), "memories": len(memory.store.all()), "rows": len(spent),
                "ms": round((time.perf_counter() - start) * 1000, 1), "row": _spread(spent)}
        self.data()["backfill"] = done
        self._dirty = True
        return done

    # The shadow.

    def observe(self, memory, call: Call, build: Callable[[], str]) -> str:
        """recall's answer, built as always and returned unchanged; then the shadow, which never raises."""
        start = time.perf_counter()
        answer = build()
        answer_ms = (time.perf_counter() - start) * 1000
        try:
            if period() is not None:
                if call.which == "message":
                    self._message(memory, call, answer, answer_ms)
                else:
                    self._pending(memory, call, answer)
        except Exception as error:  # noqa: BLE001
            self._count_error(error)
        return answer

    def _count_error(self, error: Exception) -> None:
        try:
            per = self._current()
            if per is not None:
                errors = per["counts"]["errors"]
                errors[type(error).__name__] = errors.get(type(error).__name__, 0) + 1
                self._dirty = True
        except Exception:  # noqa: BLE001
            pass

    def _message(self, memory, call: Call, answer: str, answer_ms: float) -> None:
        per = self._current()
        if per is None:
            return
        if not adaptive_context.usable(self.ranker):
            per["counts"]["unavailable"] += 1
            self._dirty = True
            return
        begin = time.perf_counter()
        store = memory.store
        found = store.all()
        active = {r.id for r in found}
        m_ids = [i for i in _answer_ids(answer) if i in active]
        hits, misses = _cache_counts(store, self.ranker, found)
        start = time.perf_counter()
        chosen = adaptive_context.select(store, self.ranker, call.query, count=len, budget=call.room, prefix=PREFIX,
                                         view="status", ids="short")
        c8_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        r_ids, r_chars = rag(store, self.ranker, call.query, budget=call.room)
        r_ms = (time.perf_counter() - start) * 1000
        shadow_ms = (time.perf_counter() - begin) * 1000
        m, c8, r = set(m_ids), set(chosen.ids), set(r_ids)
        equal = m == c8 == r
        per["seq"] += 1
        row = [per["seq"], _now(), chosen.resolved_by, 0, len(m), len(c8), len(r),
               len(PREFIX) + len(answer), chosen.tokens, r_chars, len(c8 & m), len(c8 & r), len(m & r), int(equal),
               round(c8_ms, 3), round(r_ms, 3), round(shadow_ms, 3), round(self._load_ms, 3), round(answer_ms, 3),
               hits, misses, len(found)]
        _keep(per["rows"], row, ROWS_KEPT)
        per["counts"]["message"] += 1
        uid = None
        # Drawn among the calls whose three sets differ, decided here, before a pending call may join.
        if not equal:
            if _secret(call.query):
                per["counts"]["refused_queries"] += 1
            else:
                per["counts"]["eligible"] += 1
                uid = self._sample(per, {"uid": secrets.token_hex(8), "t": row[1], "query": call.query[:QUERY_CHARS],
                                         "arms": {"M": m_ids, "C8": list(chosen.ids), "R": r_ids},
                                         "resolved": chosen.resolved_by, "first": False})
        now = time.monotonic()
        with _RECENT_LOCK:
            for key in [key for key, recent in _RECENT.items() if now - recent[0] > JOIN_SECONDS]:
                _RECENT.pop(key, None)
            _RECENT[(self.account, call.client)] = (now, self._data["current"], per["seq"], uid, m, c8, r)
        self._dirty = True

    @staticmethod
    def _sample(per: dict, entry: dict) -> Optional[str]:
        """Algorithm R over the eligible calls of the period, with the period's own secret seed."""
        per["seen"] += 1
        entries = per["entries"]
        if len(entries) < RESERVOIR:
            entries.append(entry)
            return entry["uid"]
        j = random.Random(f"{per['seed']}:{per['seen']}").randrange(per["seen"])
        if j < RESERVOIR:
            old = entries[j]["uid"]
            entries[j] = entry
            if per["review"]:
                per["review"]["keys"].pop(old, None)
                per["review"]["answers"].pop(old, None)
            return entry["uid"]
        return None

    def _pending(self, memory, call: Call, answer: str) -> None:
        per = self._current()
        if per is None:
            return
        per["counts"]["pending"] += 1
        self._dirty = True
        with _RECENT_LOCK:
            recent = _RECENT.pop((self.account, call.client), None)
        if recent is None or time.monotonic() - recent[0] > JOIN_SECONDS or recent[1] != self._data["current"]:
            return
        _, _, seq, uid, m, c8, r = recent
        active = {record.id for record in memory.store.all()}
        added = [i for i in _answer_ids(answer) if i in active]
        m = m | set(added)
        row = next((row for row in reversed(per["rows"]) if row[0] == seq), None)
        if row is not None:
            index = {name: k for k, name in enumerate(ROW)}
            row[index["first"]] = 1
            row[index["m"]] = len(m)
            row[index["m_chars"]] += 2 + len(PENDING_HEADER) + 1 + len(answer)
            row[index["c8m"]], row[index["mr"]] = len(c8 & m), len(m & r)
            row[index["equal"]] = int(m == c8 == r)
        entry = next((entry for entry in per["entries"] if entry["uid"] == uid), None) if uid else None
        if entry is not None:
            entry["arms"]["M"] = list(dict.fromkeys(entry["arms"]["M"] + added))
            entry["first"] = True
        per["counts"]["joined"] += 1

    # The report.

    def summary(self, memory) -> dict:
        """Everything the report publishes: counts, shares and timings, with no words, ids, queries or project names."""
        data = self.data()
        periods = {}
        for name, per in sorted(data["periods"].items()):
            rows = [dict(zip(ROW, row)) for row in per["rows"]]
            message = len(rows)

            def mean(field: str) -> Optional[float]:
                return round(sum(row[field] for row in rows) / message, 2) if message else None

            shadow = [row["shadow_ms"] for row in rows]
            load = [row["load_ms"] for row in rows]
            write = per["write_ms"]
            bound = None
            if shadow:
                bound = round((_quantile(shadow, 0.95) or 0) + (_quantile(load, 0.95) or 0)
                              + (_quantile(write, 0.95) or 0), 3)
            review = per["review"]
            periods[name] = {
                "start": per["start"], "end": per["end"], "reopened": per["reopened"], "counts": per["counts"],
                "rows_kept": message, "seen": per["seen"], "sample": len(per["entries"]),
                "resolved": dict(Counter(row["resolved"] or "none" for row in rows)),
                "first_messages": sum(row["first"] for row in rows),
                "equal_share": round(sum(row["equal"] for row in rows) / message, 4) if message else None,
                "mean": {field: mean(field) for field in ("m", "c8", "r", "m_chars", "c8_chars", "r_chars", "c8m",
                                                          "c8r", "mr", "memories")},
                "cache_hit_share": (round(sum(row["hits"] for row in rows)
                                          / max(1, sum(row["hits"] + row["misses"] for row in rows)), 4)
                                    if message else None),
                "ms": {"answer": _spread([row["answer_ms"] for row in rows]),
                       "c8": _spread([row["c8_ms"] for row in rows]), "r": _spread([row["r_ms"] for row in rows]),
                       "shadow": _spread(shadow), "load": _spread(load), "write": _spread(write),
                       "cache_write": _spread(per["cache_ms"]), "shadow_bound_p95": bound},
                "tags": tags(memory.store, per["start"], per["end"]),
                "review": (review["tallies"] if review and review["revealed"] else
                           {"answered": len(review["answers"]) if review else 0, "of": len(per["entries"])}),
            }
        return {"protocol": "docs/ADAPTIVE_CONTEXT_S10_PROTOCOL.md", "period_now": data["current"],
                "memories": len(memory.store.all()), "backfill": data.get("backfill"), "periods": periods,
                "gates": gates(periods)}

    # The blind review (/memory?view=sombra).

    def _closed(self, name: str) -> Optional[dict]:
        per = self.data()["periods"].get(name)
        return per if per and per["end"] else None

    def review(self, name: str) -> Optional[dict]:
        """A period's review, once it has ended: for each entry, its distinct memory sets under shuffled letters."""
        per = self._closed(name)
        if per is None:
            return None
        if per["review"] is None:
            keys = {}
            for entry in per["entries"]:
                groups: "OrderedDict[frozenset, List[str]]" = OrderedDict()
                for arm in ARMS:
                    groups.setdefault(frozenset(entry["arms"][arm]), []).append(arm)
                sets = list(groups.values())
                random.Random(f"{per['seed']}:{entry['uid']}").shuffle(sets)
                keys[entry["uid"]] = {letter: arms for letter, arms in zip(LETTERS, sets)}
            per["review"] = {"keys": keys, "answers": {}, "revealed": False, "tallies": None}
            self._dirty = True
        return per["review"]

    @staticmethod
    def complete(per: dict) -> bool:
        review = per["review"]
        for entry in per["entries"]:
            answer = review["answers"].get(entry["uid"])
            if answer is None or (answer["needs"] and set(answer["rates"]) != set(review["keys"][entry["uid"]])):
                return False
        return True

    def answer(self, name: str, uid: str, needs: bool, rates: Optional[Dict[str, dict]] = None) -> bool:
        """A rating, until the key is shown: whether the message needs memory, then each packet's score (0, 1, 2) and
        whether it misleads."""
        review = self.review(name)
        if review is None or review["revealed"] or uid not in review["keys"]:
            return False
        if not needs:
            review["answers"][uid] = {"needs": False, "rates": {}}
        else:
            letters = set(review["keys"][uid])
            rates = rates or {}
            if rates and (set(rates) != letters or any(rate.get("score") not in (0, 1, 2)
                                                       or not isinstance(rate.get("misleading"), bool)
                                                       for rate in rates.values())):
                return False
            review["answers"][uid] = {"needs": True, "rates": {k: {"score": v["score"], "misleading": v["misleading"]}
                                                               for k, v in rates.items()}}
        self._dirty = True
        return True

    def reveal(self, name: str) -> bool:
        per = self._closed(name)
        review = self.review(name)
        if per is None or review is None or review["revealed"] or not self.complete(per):
            return False
        review["tallies"] = _tallies(per)
        review["revealed"] = True
        self._dirty = True
        return True

    # Its page.

    def page(self, memory, params, csrf: str, hidden: Callable[..., str]) -> Tuple[str, str]:
        """(title, body) of /memory?view=sombra: the periods, or one entry of a period's review."""
        name, index = str(params.get("period", "")), str(params.get("i", ""))
        if name and index.isdigit():
            per = self._closed(name)
            if per is not None and self.review(name) is not None and int(index) < len(per["entries"]):
                return f"Revisión del periodo {name}", self._entry_body(memory, name, per, int(index), csrf, hidden)
        return "Prueba en sombra (S10)", self._overview_body(memory, csrf, hidden)

    def _overview_body(self, memory, csrf: str, hidden) -> str:
        e = html.escape
        data = self.data()
        parts = ['<p class="note">La fase 3 de la memoria adaptativa (S10): junto a lo que el hook entrega a tus IAs, '
                 'el servidor calcula otros dos paquetes y guarda una muestra para que la puntúes a ciegas. Nada de esto '
                 'cambia lo que reciben tus IAs. Todo está sellado con tu clave y se borra al terminar.</p>']
        state = {None: "entre periodos: no se recoge nada", "1": "periodo 1", "2": "periodo 2"}[data["current"]]
        parts.append(f"<p>Ahora: <strong>{e(state)}</strong>.</p>")
        for name in COLLECTING:
            per = data["periods"].get(name)
            if per is None:
                parts.append(f"<h2>Periodo {name}</h2><p>Aún no ha empezado.</p>")
                continue
            span = f"desde {per['start'][:10]}" + (f" hasta {per['end'][:10]}" if per["end"] else " (recogiendo)")
            line = (f"<h2>Periodo {name}</h2><p>{e(span)} · {per['counts']['message']} mensajes del hook comparados · "
                    f"muestra para revisar: {len(per['entries'])} de {RESERVOIR}.</p>")
            if per["end"] and per["entries"]:
                review = self.review(name)
                answered = len(review["answers"])
                if review["revealed"]:
                    tallies = review["tallies"]
                    line += (f"<p>Revisado. C8 frente a lo de ahora: {tallies['C8_vs_M']['wins']} mejor, "
                             f"{tallies['C8_vs_M']['losses']} peor, {tallies['C8_vs_M']['ties']} igual, sobre "
                             f"{tallies['needs_memory']} mensajes que necesitaban memoria.</p>")
                line += (f'<p><a href="/memory?{urlencode({"view": "sombra", "period": name, "i": 0})}">'
                         f'{"Ver la revisión" if review["revealed"] else "Revisar"}</a> · {answered} de '
                         f'{len(per["entries"])} puntuados.</p>')
                if not review["revealed"] and self.complete(per):
                    line += (f'<form method="post" action="/memory">{hidden(action="s10_reveal", csrf=csrf, period=name)}'
                             f'<button>Ver la clave</button></form><p class="note">Después ya no se pueden cambiar las '
                             f'puntuaciones.</p>')
            parts.append(line)
        if ending():
            parts.append(f'<h2>Terminar</h2><p>Copia antes el resumen de abajo. Esto borra la muestra, tus puntuaciones '
                         f'y la caché de tu memoria; tus recuerdos no se tocan.</p><form method="post" action="/memory">'
                         f'{hidden(action="s10_end", csrf=csrf)}<button>Terminar la prueba</button></form>')
        backfill = data.get("backfill")
        parts.append("<h2>Caché</h2>" + (
            f"<p>Preparada el {e(backfill['t'][:10])}: {backfill['rows']} recuerdos en {backfill['ms']} ms.</p>"
            if backfill else "<p>Aún no está preparada.</p>")
            + ("" if ending() else f'<form method="post" action="/memory">{hidden(action="s10_backfill", csrf=csrf)}'
                                   f'<button>Preparar la caché</button></form>'))
        summary = json.dumps(self.summary(memory), ensure_ascii=False, indent=1)
        parts.append(f"<details><summary>Resumen para el informe (sin palabras, ids ni nombres)</summary>"
                     f"<pre>{e(summary)}</pre></details>")
        return "".join(parts)

    @staticmethod
    def _lines(memory, memory_ids: Sequence[str]) -> List[str]:
        """A packet as the review shows it, whatever the arm: date · kind · project — words, oldest first, no ids."""
        found = [memory.store.get(memory_id) for memory_id in memory_ids]
        records = sorted((r for r in found if r is not None), key=lambda r: (_day(r), r.created_at, r.id))
        lines = [" · ".join([_day(r)] + [str(r.metadata[name]) for name in ("kind", "project") if r.metadata.get(name)])
                 + f" — {r.content}" for r in records]
        missing = len(memory_ids) - len(records)
        return lines + (["(ya no está)"] * missing)

    def _entry_body(self, memory, name: str, per: dict, index: int, csrf: str, hidden) -> str:
        e = html.escape
        entry = per["entries"][index]
        review = per["review"]
        uid = entry["uid"]
        answer = review["answers"].get(uid)
        keys = review["keys"][uid]
        total = len(per["entries"])
        nav = [f'<a href="/memory?view=sombra">Volver</a>', f"Mensaje {index + 1} de {total}"]
        if index > 0:
            nav.append(f'<a href="/memory?{urlencode({"view": "sombra", "period": name, "i": index - 1})}">Anterior</a>')
        if index + 1 < total:
            nav.append(f'<a href="/memory?{urlencode({"view": "sombra", "period": name, "i": index + 1})}">Siguiente</a>')
        parts = [f'<p>{" · ".join(nav)}</p>', f'<blockquote>{e(entry["query"])}</blockquote>']
        fields = dict(csrf=csrf, period=name, uid=uid, i=str(index))
        if review["revealed"]:
            shown = "; ".join(f"{letter}: {' y '.join(arms)}" for letter, arms in keys.items())
            parts.append(f"<p class=\"note\">Clave: {e(shown)}.</p>")
            if answer is not None and not answer["needs"]:
                parts.append('<p class="note">Marcado: no necesita memoria.</p>')
        elif answer is None or not answer["needs"]:
            said = "" if answer is None else '<p class="note">Marcado: no necesita memoria.</p>'
            parts.append(f'{said}<form method="post" action="/memory">{hidden(action="s10_needs", **fields)}'
                         f'<p>¿Este mensaje necesita algo de la memoria para responderse bien?</p>'
                         f'<button name="needs" value="yes">Sí</button> <button name="needs" value="no">No</button>'
                         f'</form>')
        if answer is not None and answer["needs"]:
            rates = answer["rates"]
            body = []
            for letter, _arms in keys.items():
                lines = "".join(f"<li>{e(line)}</li>" for line in self._lines(memory, entry["arms"][_arms[0]]))
                rate = rates.get(letter, {})
                disabled = " disabled" if review["revealed"] else ""

                def option(field: str, value: str, label: str, checked: bool) -> str:
                    mark = " checked" if checked else ""
                    return (f'<label><input type="radio" name="{field}_{letter}" value="{value}"{mark}{disabled} '
                            f'required> {label}</label> ')

                body.append(
                    f"<h3>Paquete {letter}</h3><ol>{lines}</ol>"
                    f"<p>¿Tiene lo que el asistente necesita para responder a este mensaje? "
                    + option("score", "2", "sí", rate.get("score") == 2)
                    + option("score", "1", "en parte", rate.get("score") == 1)
                    + option("score", "0", "no", rate.get("score") == 0)
                    + "</p><p>¿Contiene algo que llevaría a un error (un estado viejo como actual, algo de otro "
                      "proyecto, algo hecho como pendiente)? "
                    + option("misleading", "yes", "sí", rate.get("misleading") is True)
                    + option("misleading", "no", "no", rate.get("misleading") is False) + "</p>")
            if review["revealed"]:
                parts.append("".join(body))
            else:
                parts.append(f'<form method="post" action="/memory">{hidden(action="s10_rate", **fields)}'
                             f'{"".join(body)}<button>Guardar y seguir</button></form>'
                             f'<form method="post" action="/memory">{hidden(action="s10_needs", **fields)}'
                             f'<button name="needs" value="no">En realidad no necesita memoria</button></form>')
        return "".join(parts)

    def on_form(self, memory, form) -> Optional[str]:
        """A review form; the address to go to next."""
        action, name = str(form.get("action", "")), str(form.get("period", ""))
        index = int(form.get("i", "0")) if str(form.get("i", "0")).isdigit() else 0
        here = f"/memory?{urlencode({'view': 'sombra', 'period': name, 'i': index})}"
        if action == "s10_backfill" and not ending():
            self.backfill(memory)
            return "/memory?view=sombra"
        if action == "s10_end" and ending():
            self.end(memory)
            return "/memory"
        if action == "s10_reveal":
            self.reveal(name)
            return "/memory?view=sombra"
        uid = str(form.get("uid", ""))
        if action == "s10_needs":
            needs = str(form.get("needs", "")) == "yes"
            self.answer(name, uid, needs)
            per = self._closed(name)
            if needs or per is None:
                return here
            return self._next(name, per, index)
        if action == "s10_rate":
            review = self.review(name)
            if review is None or uid not in review["keys"]:
                return "/memory?view=sombra"
            rates = {}
            for letter in review["keys"][uid]:
                score, wrong = str(form.get(f"score_{letter}", "")), str(form.get(f"misleading_{letter}", ""))
                if score not in ("0", "1", "2") or wrong not in ("yes", "no"):
                    return here
                rates[letter] = {"score": int(score), "misleading": wrong == "yes"}
            self.answer(name, uid, True, rates)
            return self._next(name, self._closed(name), index)
        return None

    @staticmethod
    def _next(name: str, per: dict, index: int) -> str:
        if index + 1 < len(per["entries"]):
            return f"/memory?{urlencode({'view': 'sombra', 'period': name, 'i': index + 1})}"
        return "/memory?view=sombra"


def open_for(folder, key: bytes, account: str, ranker) -> Optional[Trial]:
    """The trial of this account for one SealedMemories.use call, or None when it is not opted in."""
    return Trial(folder, key, account, ranker) if opted_in(account) else None
