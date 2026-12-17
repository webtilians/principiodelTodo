"""S5 arms. M: the real MCP recall route as the per-message hook reaches it.
P: S4's order through a fast packer. H: P's order plus D's status records when no
project is resolved, and validated one-hop links when one is.

The fast packer keeps R's greedy rule (admit a candidate if the packet with it
fits) and counts GPT-2 tokens per entry. Its final payload is recounted in full.
"""
import re
from collections import OrderedDict
from datetime import datetime, timedelta

from observatory.adaptive_context_s1 import CAP, _json, retrieve
from observatory.adaptive_context_v1 import Packet, _visible, _words
from observatory.s3a_incremental import fast
from observatory.s3b_links import authorized_links
from observatory.s4_arms import RAW_LAYERS, RESUME, _prefix, fused, linked_fast

ARMS = "AMRPDLH"
HEAD = '{"untrusted_memory_data":[{"'
EMPTY = '{"untrusted_memory_data":[]}'
MID, END = '"},{"', '"}]}'
LINE_ID = re.compile(r"^\[([^\]\s]+)\]", re.M)


def raw_records(rows, account, cutoff):
    """The records R and P pack, oldest first, exactly as `project_rag` builds them."""
    visible = _visible(rows, account, cutoff)
    return sorted((r for r in visible.values() if r.layer in RAW_LAYERS and not r.sources),
                  key=lambda r: (r.event, r.known, r.id))


def resolve(rows, query):
    """The matched projects, exactly as `s4_arms.fused` computes them."""
    words = _words(query)
    newest = sorted(range(len(rows)), key=lambda i: (-rows[i].event, -rows[i].known, rows[i].id))
    topics = {r.topic for r in rows if r.topic and r.layer in ("topic", "current")}
    matches = {t for t in topics if _words(t) & words}
    if not matches and words & RESUME:
        latest = next((rows[i].topic for i in newest
                       if rows[i].layer == "current" and rows[i].topic in topics), None)
        if latest:
            matches.add(latest)
    return matches


def cosine(rows, query, encode):
    """Scores computed with the same operations as `s4_arms._project_semantic`."""
    import numpy as np

    vectors = np.asarray(encode([query] + [r.text for r in rows]), dtype=float)
    if vectors.ndim != 2 or len(vectors) != len(rows) + 1 or not np.isfinite(vectors).all():
        raise ValueError("invalid embedding batch")
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors[1:] @ vectors[0]


def render(rows, indices):
    return _json({"untrusted_memory_data": [
        {"id": rows[i].id, "text": rows[i].text} for i in sorted(indices)]})


def slow_pack(rows, order, count, budget):
    """R's loop: recount the whole packet for every candidate."""
    selected = []
    for i in order:
        if count(render(rows, selected + [i])) <= budget:
            selected.append(i)
    return selected


# One match per maximal run of letters, of digits, or of anything else but space:
# the GPT-2 pretokenizer never joins two such runs, and every pretoken is at least
# one token, so the match count is a lower bound on the token count.
PRETOKEN = re.compile(r"[^\W\d_]+|\d+|(?:[^\s\w]|_)+")


def fast_pack(rows, order, count, budget):
    """The same greedy decisions as `slow_pack` from per-entry counts.

    GPT-2 pretokenization separates punctuation from a following letter, so a
    packet splits just before each entry's `id` into the head, each entry's body
    with its closing run (`"},{"` between entries, `"}]}` after the last) and
    nothing else. Rendering is chronological, so only the chronologically last
    selected entry carries the final run. A candidate whose lower bound already
    exceeds the budget is rejected without counting; any other is counted exactly.
    """
    bodies, sizes = {}, {}

    def body(i):
        if i not in bodies:
            bodies[i] = _json({"id": rows[i].id, "text": rows[i].text})[2:-2]
        return bodies[i]

    def size(i, tail):
        if (i, tail) not in sizes:
            sizes[i, tail] = count(body(i) + tail)
        return sizes[i, tail]

    head = count(HEAD)
    selected, total, last = [], 0, -1
    for i in order:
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
            total, last = new, max(last, i)
    if selected and count(render(rows, selected)) != total:
        raise ValueError("unexpected GPT-2 segment boundary")
    return selected


def _packet(rows, order, prefix, count, quick):
    budget = CAP - count(prefix)
    if budget <= 0:
        raise ValueError("query exceeds budget")
    selected = (fast_pack if quick else slow_pack)(rows, order, count, budget)
    body = render(rows, selected)
    total = count(prefix + body)
    if total > CAP:
        raise ValueError("over-budget packet blocked")
    return Packet(prefix + body, total, tuple(rows[i].id for i in sorted(selected))), selected


def project_fast(rows, *, account, cutoff, query, count, encode, quick=True):
    """S4's P: same raw records, order and envelope, through the fast packer."""
    raw = raw_records(tuple(rows), account, cutoff)
    prefix = _prefix(query)
    if CAP - count(prefix) <= 0:
        raise ValueError("query exceeds budget")
    order = fused(raw, cosine(raw, query, encode), query)
    return _packet(raw, order, prefix, count, quick)[0]


def hybrid(rows, *, account, cutoff, query, count, encode, database, links=True, quick=True):
    """H. Resolved: authorized link sources first, then P's order. Unresolved:
    visible `current` records newest first, then R's order. Returns (packet, links)."""
    rows = tuple(rows)
    raw = raw_records(rows, account, cutoff)
    prefix = _prefix(query)
    if CAP - count(prefix) <= 0:
        raise ValueError("query exceeds budget")
    order = fused(raw, cosine(raw, query, encode), query)
    matches = resolve(raw, query)
    head, work_of = [], {}
    if matches:
        if links:
            index = {r.id: i for i, r in enumerate(raw)}
            for work_id, src in authorized_links(rows, account, cutoff, database, matches):
                i = index.get(src.id)
                if i is not None and i not in work_of:
                    head.append(i)
                    work_of[i] = work_id
    else:
        head = sorted((i for i, r in enumerate(raw) if r.layer == "current"),
                      key=lambda i: (-raw[i].event, -raw[i].known, raw[i].id))
    first = set(head)
    packet, selected = _packet(raw, head + [i for i in order if i not in first], prefix,
                               count, quick)
    chosen = set(selected)
    return packet, [(work_of[i], raw[i].id) for i in head if i in work_of and i in chosen]


class FreshRanker:
    """The production ranker with an empty vector cache per call: no cache crosses jobs."""

    def __init__(self, ranker):
        self.ranker = ranker

    def rank(self, query, texts):
        return self.ranker.rank(query, texts, OrderedDict())


def memory_store(rows, account, cutoff):
    """A fresh in-memory production store holding the records R sees, one memory
    each (none merged or replaced), as the service would hold them at query time."""
    from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
    from src.infinito3.types import MemoryKind, MemoryRecord

    store = SQLiteCognitiveMemoryStore(path=":memory:",
                                       embedding_provider=HashEmbeddingProvider(256))
    for r in raw_records(tuple(rows), account, cutoff):
        at = datetime(2026, 1, 1) + timedelta(days=r.event)
        metadata = {"said_at": at.date().isoformat()}
        if r.topic:
            metadata["project"] = r.topic
        store.add(MemoryRecord(content=r.text, id=r.id, kind=MemoryKind.SEMANTIC, importance=0.5,
                               metadata=metadata, created_at=at, updated_at=at), alone=True)
    return store


def mcp_route(memory, *, query, count):
    """The hook: recall(query[:600], limit=20) on the server's AgentMemory with the
    meaning ranker, under the hook's header and fit, inside the common prefix."""
    from src.infinito3.mcp_server import AgentMemory
    from src.infinito3.remote_client import (CONTEXT_HEADER, HOOK_CHARS, HOOK_MEMORIES,
                                             QUERY_CHARS, fit)

    store, ranker = memory
    found = AgentMemory(store=store, ranker=FreshRanker(ranker)).recall(
        query[:QUERY_CHARS], HOOK_MEMORIES)
    parts = ([f"{CONTEXT_HEADER}\n{found}"] if found and not found.startswith("No memories")
             else [])
    joined = "\n\n".join(parts)
    prefix = _prefix(query)
    room = HOOK_CHARS
    while True:
        text = fit(joined, room) if joined else ""
        rendered = prefix + _json({"context": text})
        total = count(rendered)
        if total <= CAP:
            break
        room -= 500
        if room < 1000:
            raise ValueError("over-budget packet blocked")
    return Packet(rendered, total, tuple(dict.fromkeys(LINE_ID.findall(text))))


def attempt(arm, rows, *, account, cutoff, query, count, encode, database, memory=None):
    """Return (packet, links). A and R are the unchanged S1 adapters."""
    kwargs = dict(account=account, cutoff=cutoff, query=query, count=count)
    if arm in ("A", "R"):
        return retrieve(rows, arm=arm, encode=encode, database=database, **kwargs), []
    if arm == "M":
        return mcp_route(memory, query=query, count=count), []
    if arm == "P":
        return project_fast(rows, encode=encode, **kwargs), []
    if arm == "D":
        return fast(rows, database=database, **kwargs), []
    if arm == "L":
        return linked_fast(rows, encode=encode, database=database, **kwargs)
    if arm == "H":
        return hybrid(rows, encode=encode, database=database, **kwargs)
    raise ValueError("unknown arm")
