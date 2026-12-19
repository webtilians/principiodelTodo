"""Adaptive context: phase 2 of #365 (docs/ADAPTIVE_CONTEXT_S7_PROTOCOL.md). Research, off by default.

Only with INFINITO_ADAPTIVE_CONTEXT=on and a meaning ranker (semantic.py) loaded:
- each memory written from then on keeps its meaning vector in the account's own store, in a row written in the
  same transaction as the memory (table meaning_cache), so that a selection need not work it out again;
- select() picks, for a question, the memories that fit a token budget. When the question names a project (or asks
  to resume, for the most recently active one), that project's memories come first, by meaning and recency. When
  not, what overview shows of each project comes first: its newest memory and its newest open items. The rest
  follow by meaning.
- With view="status" (S8, docs/ADAPTIVE_CONTEXT_S8_PROTOCOL.md), a project's status comes from memories of kind
  "status", which remember accepts only with the flag on: when the question names no project, each project gives its
  newest status and its newest open items, the projects whose newest such record is newest first; and a question
  that asks to resume, naming no project, resumes the first of them.
- With ids="short" (S8), each memory in the packet is shown by the shortest prefix of its id, at least 8
  characters, that no other memory of the account starts with; Selection.aliases maps them back. No tool accepts
  such a prefix yet.
- With tags="complete" (S9, docs/ADAPTIVE_CONTEXT_S9_PROTOCOL.md), which needs view="status", the status view and
  the resume rule read each memory's project and kind as given or, where one is missing, as completed from what the
  account holds: a memory with no project takes the one project, among those the memories read are tagged with,
  that its words name as a whole word; a memory with no kind but a project takes the kind that at least 3 of its 5
  nearest memories with a given kind share. Nothing is stored; Selection.completed says what was completed.

No tool returns what select() picks: it is reachable only in process, for the research run. Whether people ever
see it is phase 3's question. A forgotten memory's row goes with it, with the flag on or off
(SQLiteCognitiveMemoryStore.purge).

Standard library only. numpy is needed only where the ranker already needs it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .mcp_server import OPEN_KINDS, OVERVIEW_OPEN_ITEMS, STATUS_KIND, _day, _is_about

FLAG = "INFINITO_ADAPTIVE_CONTEXT"
TABLE = "meaning_cache"
SCHEMA = (f"CREATE TABLE IF NOT EXISTS {TABLE} (memory_id TEXT PRIMARY KEY, model TEXT NOT NULL, "
          "content_sha256 TEXT NOT NULL, vector BLOB NOT NULL)")
# The ranker's files that decide a vector: a row made with other files is never used.
MODEL_FILES = ("pieces.txt", "scores.f32", "model.safetensors")
# A question with one of these words and no project's name asks to resume the latest work.
RESUME = frozenset({"continúa", "continua", "seguimos", "continuamos", "retoma", "resume", "continue"})
FUSION = 60
BUDGET = 2000
VIEWS = ("overview", "status")
ID_FORMS = ("full", "short")
TAG_FORMS = ("given", "complete")
SHORT_ID = 8
# S9's kind completion, fixed before any data: the nearest memories with a given kind, and the votes a kind needs.
NEIGHBOURS = 5
VOTES = 3
# Cosines are compared to this many decimals, so that equal vectors tie, whatever order the arithmetic took.
COSINE_DECIMALS = 12
HEAD = '{"untrusted_memory_data":[{"'
EMPTY = '{"untrusted_memory_data":[]}'
MID, END = '"},{"', '"}]}'
# One match per maximal run of letters, of digits, or of anything else but space: GPT-2's pretokenizer never joins
# two such runs and each is at least one token, so the count of matches is a lower bound on the token count.
PRETOKEN = re.compile(r"[^\W\d_]+|\d+|(?:[^\s\w]|_)+")


def enabled() -> bool:
    return os.environ.get(FLAG, "").strip().lower() == "on"


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


_MODELS: Dict[str, str] = {}


def fingerprint(folder) -> str:
    """The SHA-256 of the ranker's model files, worked out once per process."""
    key = str(Path(folder).resolve())
    if key not in _MODELS:
        whole = hashlib.sha256()
        for name in MODEL_FILES:
            one = hashlib.sha256()
            with (Path(folder) / name).open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    one.update(block)
            whole.update(f"{name}:{one.hexdigest()}\n".encode())
        _MODELS[key] = whole.hexdigest()
    return _MODELS[key]


def usable(ranker) -> bool:
    """numpy, and a ranker whose vectors come from model files in its folder."""
    folder = getattr(ranker, "folder", None)
    return (_numpy() is not None and callable(getattr(ranker, "vector", None)) and folder is not None
            and all((Path(folder) / name).is_file() for name in MODEL_FILES))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _has_table(connection) -> bool:
    return connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                              (TABLE,)).fetchone() is not None


class CacheWriter:
    """What SQLiteCognitiveMemoryStore.add calls inside its transaction, right after it inserts a memory: the
    memory's vector in its own row. If either insert fails, neither is kept. last_ms is what the latest row took:
    the cache's part of a write."""

    def __init__(self, ranker):
        self.ranker = ranker
        self.model = fingerprint(ranker.folder)
        self.last_ms = 0.0

    def __call__(self, connection, record) -> None:
        start = time.perf_counter()
        # A cache of its own, so nothing computed here makes a later selection faster.
        vector = self.ranker.vector(record.content, OrderedDict())
        connection.execute(SCHEMA)
        connection.execute(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?, ?, ?)",
                           (record.id, self.model, _digest(record.content), vector.tobytes()))
        self.last_ms = (time.perf_counter() - start) * 1000


def attach(store, ranker) -> Optional[CacheWriter]:
    """Keep each new memory's vector from now on (mcp_server.AgentMemory, with the flag on). Without numpy or a
    ranker with its model files, nothing is attached and every write stays as it was."""
    if not usable(ranker):
        return None
    writer = CacheWriter(ranker)
    store.on_insert = writer
    return writer


def backfill(store, ranker) -> List[float]:
    """Write the rows that the store's active memories lack, or have from another model or other words: an
    operator's step per account, for memories saved before the flag was on. Idempotent. Returns the milliseconds
    each row written took."""
    if not usable(ranker):
        raise RuntimeError("the adaptive context needs numpy and a meaning ranker")
    model = fingerprint(ranker.folder)
    memories = store.all()
    spent = []
    with store._lock, store._conn:
        store._conn.execute(SCHEMA)
        kept = {row[0]: (row[1], row[2]) for row in
                store._conn.execute(f"SELECT memory_id, model, content_sha256 FROM {TABLE}")}
        for record in memories:
            digest = _digest(record.content)
            if kept.get(record.id) == (model, digest):
                continue
            start = time.perf_counter()
            vector = ranker.vector(record.content, OrderedDict())
            store._conn.execute(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?, ?, ?)",
                                (record.id, model, digest, vector.tobytes()))
            spent.append((time.perf_counter() - start) * 1000)
    return spent


def _cached(store, model: str, wanted: Dict[str, str]) -> Dict[str, bytes]:
    """The rows of the memories wanted ({id: content hash}) made by this model from these words. Reads only."""
    with store._lock:
        if not _has_table(store._conn):
            return {}
        rows = store._conn.execute(f"SELECT memory_id, model, content_sha256, vector FROM {TABLE}").fetchall()
    return {row[0]: row[3] for row in rows if row[1] == model and wanted.get(row[0]) == row[2]}


@dataclass(frozen=True)
class Selection:
    """rendered is the prefix and the packet; ids are the memories in it, oldest first; status the status records
    placed first when no project was matched; projects the matched ones; split where the time went (ms).
    resolved_by says how the projects were matched: "name", "resume" or "" (none). aliases maps each short id in
    the packet to its memory's id (ids="short"; empty otherwise). completed maps the id of each memory whose
    project or kind the call completed (tags="complete") to the fields it completed and their values."""

    rendered: str
    tokens: int
    ids: Tuple[str, ...]
    status: Tuple[str, ...] = ()
    projects: Tuple[str, ...] = ()
    split: Dict[str, float] = field(default_factory=dict)
    resolved_by: str = ""
    aliases: Dict[str, str] = field(default_factory=dict)
    completed: Dict[str, Dict[str, str]] = field(default_factory=dict)


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _words(text: str) -> set:
    return set(re.findall(r"\w+", text.casefold()))


def _render(rows: Sequence[Tuple[str, str]], indices) -> str:
    return _json({"untrusted_memory_data": [{"id": rows[i][0], "text": rows[i][1]} for i in sorted(indices)]})


def _pack(rows: Sequence[Tuple[str, str]], order: Sequence[int], count: Callable[[str], int], budget: int,
          limit: Optional[int] = None, max_chars: Optional[int] = None) -> List[int]:
    """S5's fast packer: one greedy pass that admits each candidate if the packet still fits, counting each entry
    once. Rendering is oldest first, so only the chronologically last entry carries the closing run; a packet
    splits just before each entry's "id" into its head, each entry with its closing run, and nothing else. A
    candidate whose lower bound already exceeds the budget is passed over without counting. limit and max_chars
    only pass over more candidates. The final packet is counted again in full: any difference is an error."""
    bodies: Dict[int, str] = {}
    sizes: Dict[Tuple[int, str], int] = {}

    def body(i: int) -> str:
        if i not in bodies:
            bodies[i] = _json({"id": rows[i][0], "text": rows[i][1]})[2:-2]
        return bodies[i]

    def size(i: int, tail: str) -> int:
        if (i, tail) not in sizes:
            sizes[i, tail] = count(body(i) + tail)
        return sizes[i, tail]

    head = count(HEAD)
    selected: List[int] = []
    total, last, chars = 0, -1, len(EMPTY)
    for i in order:
        if limit is not None and len(selected) >= limit:
            break
        more = len(body(i)) + 4 + (1 if selected else 0)
        if max_chars is not None and chars + more > max_chars:
            continue
        if not selected:
            base, tail = head, END
        elif i > last:
            base, tail = total - size(last, END) + size(last, MID), END
        else:
            base, tail = total, MID
        if base + len(PRETOKEN.findall(body(i) + tail)) > budget:
            continue
        new = base + size(i, tail)
        if new <= budget:
            selected.append(i)
            total, last, chars = new, max(last, i), chars + more
    if selected and count(_render(rows, selected)) != total:
        raise ValueError("unexpected GPT-2 segment boundary")
    if len(_render(rows, selected)) != chars:
        raise ValueError("unexpected packet length")
    return selected


def _project(record) -> str:
    return str(record.metadata.get("project") or "").strip()


def _status(memories, newest: Sequence[int]) -> List[int]:
    """What overview shows, as records: the projects most recently active first, each with its newest memory and
    then its newest open items, up to OVERVIEW_OPEN_ITEMS, without repeats. Untagged memories give none."""
    groups: Dict[str, List[int]] = {}
    for i in newest:
        name = _project(memories[i]).casefold()
        if name:
            groups.setdefault(name, []).append(i)
    head, seen = [], set()
    for found in groups.values():
        still_open = [i for i in found if memories[i].metadata.get("kind") in OPEN_KINDS][:OVERVIEW_OPEN_ITEMS]
        for i in [found[0]] + still_open:
            if i not in seen:
                seen.add(i)
                head.append(i)
    return head


def _status_view(memories, newest: Sequence[int], tags=None) -> List[int]:
    """S8's status view, as records: each project's newest memory of kind status, if it has one, then its newest
    open items, up to OVERVIEW_OPEN_ITEMS; a project with neither gives nothing. The projects go newest first by the
    newest record they give. Untagged memories give none. tags (S9), if given, is each memory's project, casefolded,
    and its kind, read instead of the memory's own."""
    projects, kinds = tags if tags is not None else ([_project(r).casefold() for r in memories],
                                                     [r.metadata.get("kind") for r in memories])
    groups: Dict[str, List[int]] = {}
    for i in newest:
        name = projects[i]
        if name:
            groups.setdefault(name, []).append(i)
    rank = {i: k for k, i in enumerate(newest)}
    blocks = []
    for found in groups.values():
        status = [i for i in found if kinds[i] == STATUS_KIND][:1]
        still_open = [i for i in found if kinds[i] in OPEN_KINDS][:OVERVIEW_OPEN_ITEMS]
        if status or still_open:
            blocks.append(status + still_open)
    blocks.sort(key=lambda block: min(rank[i] for i in block))
    return [i for block in blocks for i in block]


def _complete(memories, vectors, names: Dict[str, str], np) -> Tuple[List[str], List[str], Dict[str, Dict[str, str]]]:
    """S9's tags: each memory's project, casefolded, and kind, as given or as completed, and what was completed
    ({id: {field: value}}). names maps each known project (the tags of the memories read), casefolded, to how it is
    shown. Given tags are never changed, and a completed kind never votes."""
    projects = [_project(r).casefold() for r in memories]
    kinds = [str(r.metadata.get("kind") or "") for r in memories]
    completed: Dict[str, Dict[str, str]] = {}
    for i, record in enumerate(memories):
        if not projects[i]:
            named = [key for key in sorted(names) if _is_about(record, key)]
            if len(named) == 1:
                projects[i] = named[0]
                completed[record.id] = {"project": names[named[0]]}
    # Voters by id, so that among equal cosines the lower id comes first.
    voters = sorted((i for i in range(len(memories)) if kinds[i]), key=lambda i: memories[i].id)
    need = [i for i in range(len(memories)) if not kinds[i] and projects[i]]
    if not need or not voters:
        return projects, kinds, completed
    matrix = np.stack([vectors[i] for i in range(len(memories))]).astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    unit = matrix / np.where(norms > 0, norms, 1.0)[:, None]
    cosines = np.round(unit[need] @ unit[voters].T, COSINE_DECIMALS)
    many = len(voters) > NEIGHBOURS
    # Each row's NEIGHBOURS-th largest cosine: the nearest are among those at or above it.
    kth = -np.partition(-cosines, NEIGHBOURS - 1, axis=1)[:, NEIGHBOURS - 1] if many else None
    for row, i in enumerate(need):
        candidates = np.flatnonzero(cosines[row] >= kth[row]) if many else range(len(voters))
        nearest = sorted(candidates, key=lambda j: (-cosines[row, j], j))[:NEIGHBOURS]
        votes: Dict[str, int] = {}
        for j in nearest:
            votes[kinds[voters[j]]] = votes.get(kinds[voters[j]], 0) + 1
        kind, top = max(votes.items(), key=lambda kv: kv[1])
        if top >= VOTES:
            kinds[i] = kind
            completed.setdefault(memories[i].id, {})["kind"] = kind
    return projects, kinds, completed


def _short_ids(ids: Sequence[str]) -> Dict[str, str]:
    """Each id's shortest prefix, at least SHORT_ID characters, that no other id starts with (the whole id when
    none is shorter)."""
    ordered = sorted(set(ids))

    def common(a: str, b: str) -> int:
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    short = {}
    for k, one in enumerate(ordered):
        shared = common(one, ordered[k - 1]) if k else 0
        if k + 1 < len(ordered):
            shared = max(shared, common(one, ordered[k + 1]))
        short[one] = one[:max(SHORT_ID, shared + 1)]
    return short


def select(store, ranker, query: str, *, count: Callable[[str], int], budget: int = BUDGET, prefix: str = "",
           project: Optional[str] = None, kind: Optional[str] = None, limit: Optional[int] = None,
           max_chars: Optional[int] = None, use_cache: bool = True, view: str = "overview",
           ids: str = "full", tags: str = "given") -> Selection:
    """The account's memories that best fit query, within budget tokens of count, prefix included.

    project, kind, limit and max_chars mean what they mean in recall: memories about that project (as recall
    finds them), of that kind exactly, at most that many, and at most that many characters in the packet.
    use_cache=False works out every vector now, as for memories saved before the cache: the packet is the same.
    view="status" reads each project's status from memories of kind status; ids="short" shows short ids;
    tags="complete" completes missing projects and kinds where the status view and the resume rule read them (see
    the module's notes). Reads only."""
    if view not in VIEWS or ids not in ID_FORMS or tags not in TAG_FORMS:
        raise ValueError("view is overview or status, ids full or short, and tags given or complete")
    if tags == "complete" and view != "status":
        raise ValueError('tags="complete" needs view="status"')
    np = _numpy()
    if np is None or not usable(ranker):
        raise RuntimeError("the adaptive context needs numpy and a meaning ranker")
    if max_chars is not None and max_chars < len(EMPTY):
        raise ValueError(f"max_chars must be at least {len(EMPTY)}")
    spent = [0.0]

    def timed(call):
        def wrapped(arg):
            start = time.perf_counter()
            try:
                return call(arg)
            finally:
                spent[0] += time.perf_counter() - start
        return wrapped

    counted = timed(count)
    local: "OrderedDict[str, object]" = OrderedDict()  # this call's own: nothing carries over to the next one
    vector = timed(lambda text: ranker.vector(text, local))
    begin = time.perf_counter()
    found = store.all()
    short = _short_ids([r.id for r in found]) if ids == "short" else {}
    if project:
        found = [r for r in found if _is_about(r, project)]
    if kind:
        found = [r for r in found if r.metadata.get("kind") == kind]
    # Oldest first by when each was said, then by when it was written, then by id.
    written = {r.id: i for i, r in enumerate(found)}
    memories = sorted(found, key=lambda r: (_day(r), written[r.id], r.id))
    n = len(memories)
    newest = list(range(n - 1, -1, -1))
    room = budget - counted(prefix)
    if room <= 0:
        raise ValueError("query exceeds budget")

    asked = vector(query)
    vectors: List[object] = [None] * n
    read = 0.0
    if use_cache:
        start = time.perf_counter()
        rows = _cached(store, fingerprint(ranker.folder), {r.id: _digest(r.content) for r in memories})
        for i, record in enumerate(memories):
            blob = rows.get(record.id)
            if blob is not None and len(blob) == asked.nbytes:
                vectors[i] = np.frombuffer(blob, dtype=np.float32)
        read = time.perf_counter() - start
    for i, record in enumerate(memories):
        if vectors[i] is None:
            vectors[i] = vector(record.content)
    scores = np.stack(vectors) @ asked if n else np.zeros(0, dtype=np.float32)
    semantic = sorted(range(n), key=lambda i: (-float(scores[i]), memories[i].id))

    words = _words(query)
    names: Dict[str, str] = {}
    for record in memories:
        if _project(record):
            names.setdefault(_project(record).casefold(), _project(record))
    matches = [names[k] for k in sorted(names) if _words(names[k]) & words]
    resolved_by = "name" if matches else ""
    # S9: tags are completed only where they are read, the status view when no project is named.
    tagged, completed, tags_ms = None, {}, 0.0
    if tags == "complete" and not matches:
        start = time.perf_counter()
        projects, kinds, completed = _complete(memories, vectors, names, np)
        tagged = (projects, kinds)
        tags_ms = (time.perf_counter() - start) * 1000

    def project_of(i: int) -> str:
        """The project the resume rule reads, as shown: the given one, else the completed one."""
        if tagged is None or _project(memories[i]):
            return _project(memories[i])
        return names.get(tagged[0][i], "")

    view_head = _status_view(memories, newest, tagged) if view == "status" else []
    if not matches and words & RESUME:
        latest = view_head[0] if view_head else next((i for i in newest if project_of(i)), None)
        if latest is not None:
            matches, resolved_by = [project_of(latest)], "resume"
    status: List[int] = []
    if matches:
        inside = {i for i in range(n) if any(_is_about(memories[i], name) for name in matches)}
        by_meaning = {i: k for k, i in enumerate((i for i in semantic if i in inside), 1)}
        by_recency = {i: k for k, i in enumerate((i for i in newest if i in inside), 1)}
        head = sorted(inside, key=lambda i: (-(1 / (FUSION + by_meaning[i]) + 1 / (FUSION + by_recency[i])),
                                             memories[i].id))
    else:
        head = status = view_head if view == "status" else _status(memories, newest)
    first = set(head)
    order = head + [i for i in semantic if i not in first]
    rows = [(short.get(r.id, r.id), r.content) for r in memories]
    selected = _pack(rows, order, counted, room, limit, max_chars)
    body = _render(rows, selected)
    total = counted(prefix + body)
    if total > budget:
        raise ValueError("over-budget packet blocked")
    elapsed = time.perf_counter() - begin
    split = dict(read_ms=read * 1000, model_ms=spent[0] * 1000,
                 rest_ms=(elapsed - read - spent[0]) * 1000 - tags_ms)
    if tags == "complete":
        split["tags_ms"] = tags_ms
    return Selection(prefix + body, total, tuple(memories[i].id for i in sorted(selected)),
                     tuple(memories[i].id for i in status), tuple(matches), split, resolved_by,
                     {short[memories[i].id]: memories[i].id for i in selected} if short else {}, completed)
