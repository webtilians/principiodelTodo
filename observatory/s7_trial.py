"""Execute the frozen S7 schedule once. Labels are never read here.

C and C0 are `adaptive_context.select` with and without its write-time cache, on the account the writer filled
through `AgentMemory.remember`, sealed once and opened per attempt through `SealedMemories.use`. M is S5's
`mcp_route`, M1 adds the hook's first-message recall of pending work, and R and A are S1's adapters, all on that
account. P, D and H are S5's arms on the evaluator's labels, unchanged.
"""
import json
import os
import random
import site
import sys
import tempfile
import time
from collections import OrderedDict
from datetime import date
from pathlib import Path

if os.environ.get("S7_SITE"):  # cryptography (and, for DEV's server check, the MCP SDK), after the venv's own
    site.addsitedir(os.environ["S7_SITE"])

from observatory.adaptive_context_s1 import CAP, _json, checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Packet, Record
from observatory.s1_trial import digest
from observatory.s4_arms import _prefix
from observatory.s5_arms import LINE_ID, FreshRanker, memory_store, mcp_route
from observatory.s5_arms import attempt as s5_attempt
from observatory.s5_histories import CONDITIONS, generate
from observatory.s5_reader import read
from observatory.s5_trial import ranker, snapshot
from observatory.s7_writer import EPOCH, check_active, draws, execute as write_all, plan

ORDER = 7181218
WARMUP = "public-warmup-S7"
ARMS = ("C", "C0", "M", "M1", "R", "A", "P", "D", "H")
REAL = ("C", "C0", "M", "M1", "R", "A")
SAME = ("text", "ids", "tokens")


class Owners:
    """Where SealedMemories keeps each account's sealed file: one folder per account, in the job's own folder."""

    def __init__(self, root):
        self.root = Path(root)

    def memory_folder(self, name):
        return self.root / name


def fresh_memory(meaning):
    """An empty account as the service opens it, with the flag on: the writer's hook attached."""
    from src.infinito3.mcp_server import AgentMemory
    from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore

    return AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(256)),
                       ranker=meaning)


def records(store, account):
    """The account's active memories as S1 records, for R and A: ID, content and the day each was said."""
    from src.infinito3.mcp_server import _day

    rows = []
    for m in store.all():
        day = (date.fromisoformat(_day(m)) - EPOCH).days
        rows.append(Record(id=m.id, account=account, layer="original", topic="", text=m.content,
                           event=day, known=day))
    return rows, max((r.event for r in rows), default=0)


class AttemptRanker:
    """One vector cache for the pending recalls of one M1 attempt: the same answers as a fresh cache per call."""

    def __init__(self, ranker):
        self.ranker = ranker
        self.cache = OrderedDict()

    def rank(self, query, texts):
        return self.ranker.rank(query, texts, self.cache)


def _fitted(joined, prefix, count, counted):
    """The protocol's fitting of a joined text: fit at HOOK_CHARS, then refit with 500 fewer characters, as M, down
    to 1,000. Returns the packet, or None where M's loop would block it. Exact shortcuts only: a count is
    remembered per text, and once fit cuts no further (the text equals the one at 1,000) every smaller room gives
    the same text, so the loop stops there."""
    from src.infinito3.remote_client import HOOK_CHARS, fit

    floor = fit(joined, 1000) if joined else ""
    room = HOOK_CHARS
    while room >= 1000:
        text = fit(joined, room) if joined else ""
        rendered = prefix + _json({"context": text})
        if rendered not in counted:
            counted[rendered] = count(rendered)
        if counted[rendered] <= CAP:
            return Packet(rendered, counted[rendered], tuple(dict.fromkeys(LINE_ID.findall(text))))
        if text == floor:
            return None
        room -= 500
    return None


def first_message(store, meaning, *, query, count):
    """M1: the hook on a session's first message. The recall of the message and the recall of pending work,
    each under its header, joined and fitted as remote_client.context does, then refitted as M. Returns
    (packet, pending limit).

    DEV found that with HOOK_PENDING items the protocol's fitting often cannot bring the packet within 2,000
    tokens: fit never cuts a line under 100 characters, so M's loop blocks it. Only then, the pending limit is
    lowered by one and the same fitting repeated; at limit 0 the packet is M's. The pending recalls of one attempt
    share one vector cache, which changes no answer."""
    from src.infinito3.mcp_server import AgentMemory
    from src.infinito3.remote_client import CONTEXT_HEADER, HOOK_MEMORIES, HOOK_PENDING, PENDING_HEADER, QUERY_CHARS

    memory = AgentMemory(store=store, ranker=FreshRanker(meaning))
    found = memory.recall(query[:QUERY_CHARS], HOOK_MEMORIES)
    memory.ranker = AttemptRanker(meaning)
    prefix = _prefix(query)
    counted = {}
    for limit in range(HOOK_PENDING, -1, -1):
        pending = memory.recall("pending work", limit, kind="pending") if limit else None
        joined = "\n\n".join(f"{header}\n{text}" for header, text in ((CONTEXT_HEADER, found),
                                                                      (PENDING_HEADER, pending))
                             if text and not text.startswith("No memories"))
        packet = _fitted(joined, prefix, count, counted)
        if packet is not None:
            return packet, limit
    raise ValueError("over-budget packet blocked")


def real_attempt(arm, memory, *, account, query, count, encode):
    """One arm on the opened account. Returns (packet, extra)."""
    from src.infinito3 import adaptive_context

    if arm in ("C", "C0"):
        found = adaptive_context.select(memory.store, memory.ranker, query, count=count, prefix=_prefix(query),
                                        use_cache=arm == "C")
        return Packet(found.rendered, found.tokens, found.ids), dict(
            status=list(found.status), projects=list(found.projects), **found.split)
    if arm == "M":
        return mcp_route((memory.store, memory.ranker), query=query, count=count), {}
    if arm == "M1":
        packet, limit = first_message(memory.store, memory.ranker, query=query, count=count)
        return packet, dict(pending_limit=limit)
    rows, cutoff = records(memory.store, account)
    return retrieve(rows, account=account, cutoff=cutoff, query=query, arm=arm, count=count, encode=encode,
                    database=None), {}


def write_account(meaning, ops, level, drops, raw, sealed, name, key, exact=False):
    """The writer on a fresh account, then one seal. Returns the job's write record and the ID map."""
    memory = fresh_memory(meaning)
    try:
        mapping = {}
        log = write_all(memory, ops, level, drops, mapping)
        refused = [e[0] for e in log if e[1] == "refused"]
        merges = check_active(memory.store, raw, mapping, refused) if raw is not None else 0
        if exact:  # DEV: every row is the ranker's own vector of the stored words, in bytes
            for row in memory.store._conn.execute("SELECT memory_id, vector FROM meaning_cache"):
                record = memory.store.get(row[0])
                if record is None or row[1] != memory.ranker.vector(record.content, OrderedDict()).tobytes():
                    raise AssertionError(("inexact cache row", row[0]))
        start = time.perf_counter()
        image = memory.store.to_bytes()
        sealed.write(name, key, image)
        seal_ms = (time.perf_counter() - start) * 1000
    finally:
        memory.close()
    from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore

    start = time.perf_counter()
    bare = SQLiteCognitiveMemoryStore.from_bytes(image, HashEmbeddingProvider(256))
    open_ms = (time.perf_counter() - start) * 1000
    with bare._conn:
        bare._conn.execute("DROP TABLE IF EXISTS meaning_cache")
    plain = bare.to_bytes()
    bare.close()
    start = time.perf_counter()
    bare = SQLiteCognitiveMemoryStore.from_bytes(plain, HashEmbeddingProvider(256))
    plain_open_ms = (time.perf_counter() - start) * 1000
    try:  # the operator's backfill on the same memories without their rows, timed per memory
        from src.infinito3 import adaptive_context

        backfill = adaptive_context.backfill(bare, meaning)
        if len(backfill) != len(bare.all()):
            raise AssertionError("backfill did not fill every memory")
    finally:
        bare.close()
    return dict(log=log, merges=merges, refused=refused, seal_ms=seal_ms, bytes=len(image),
                plain_bytes=len(plain), open_ms=open_ms, plain_open_ms=plain_open_ms, backfill=backfill), mapping


def prepare(db, rows, case, h, condition, writer, meaning, sealed, keys, exact=False):
    """The job's writes, in order, each timed: the label checkpoint and store, the account, the second account."""
    start = time.perf_counter()
    checkpoint(db, rows, case, h["cutoff"], save=True)
    write_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    store = memory_store(rows, case, h["cutoff"])
    store_ms = (time.perf_counter() - start) * 1000
    store.close()
    ops, raw, foreign = plan(case, h, condition)
    level, drops = writer["writer"], writer["drops"]
    job = dict(case=case, condition=condition, writer=level, write_ms=write_ms, store_ms=store_ms)
    try:
        account, mapping = write_account(meaning, ops, level, drops, raw, sealed, case, keys[case], exact)
        second, other = write_account(meaning, [("write", foreign)], level, drops, None, sealed,
                                      foreign.account, keys[foreign.account], exact)
        job.update(account=account, second=dict(second, account=foreign.account, id=other[foreign.id]),
                   raw=[mapping[r.id] for r in raw if r.id in mapping])
    except Exception as exc:
        job["write_error"] = repr(exc)
    return job


def run_job(case, h, condition, writer, count, encode, meaning, arms, exact=False):
    from src.infinito3.remote import SealedMemories

    rows, raw = snapshot(case, h, condition)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "work.sqlite"
        sealed = SealedMemories(Owners(Path(tmp) / "accounts"), ranker=meaning)
        keys = {}
        for r in rows:
            keys.setdefault(r.account, os.urandom(32))
        job = prepare(db, rows, case, h, condition, writer, meaning, sealed, keys, exact)
        real_raw = set(job.get("raw", ()))
        for arm in arms:
            result = {}
            start = time.perf_counter()
            try:
                if arm in REAL:
                    if "write_error" in job:
                        raise RuntimeError("the account was not written as intended")
                    opened = [0.0, 0.0]

                    def action(memory, arm=arm):
                        opened[0] = time.perf_counter()
                        packet, extra = real_attempt(arm, memory, account=case, query=h["query"], count=count,
                                                     encode=encode)
                        answer = read(packet)
                        opened[1] = time.perf_counter()
                        return packet, extra, answer

                    packet, extra, answer = sealed.use(case, keys[case], action, writes=False)
                    elapsed = (opened[1] - opened[0]) * 1000
                    result.update(open_ms=(opened[0] - start) * 1000, **extra)
                    links, hits = [], len(real_raw.intersection(packet.ids))
                else:
                    packet, links = s5_attempt(arm, rows, account=case, cutoff=h["cutoff"], query=h["query"],
                                               count=count, encode=encode, database=db)
                    answer = read(packet)
                    elapsed = (time.perf_counter() - start) * 1000
                    hits = len(raw.intersection(packet.ids))
                result.update(text=packet.rendered, action=answer["action"], ids=list(packet.ids),
                              tokens=packet.tokens, links=links, raw_hits=hits)
            except Exception as exc:
                elapsed = (time.perf_counter() - start) * 1000
                result = dict(error=repr(exc))
            result.update(case=case, condition=condition, arm=arm, ms=elapsed)
            results.append(result)
    return job, results


def execute(cases, writers, root, count, encode, meaning, order=ORDER, exact=False):
    jobs = [(k, c) for k in sorted(cases) for c in CONDITIONS]
    rng = random.Random(order)
    rng.shuffle(jobs)
    with (root / "runs.jsonl").open("x", encoding="utf8") as out, \
            (root / "writes.jsonl").open("x", encoding="utf8") as log:
        for i, (case, condition) in enumerate(jobs, 1):
            arms = list(ARMS)
            rng.shuffle(arms)
            job, results = run_job(case, cases[case], condition, writers[case], count, encode, meaning, arms,
                                   exact)
            print(json.dumps(job, ensure_ascii=False), file=log, flush=True)
            for result in results:
                print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            if i % 60 == 0:
                print(i * len(ARMS), "attempts", flush=True)


def models(folder):
    """Load the pinned models once, then write and run every arm once on a public history."""
    count, encode = local_models(Path(os.environ["S1_MODEL_CACHE"]))
    encode(["warmup"])
    count("warmup")
    meaning = ranker(folder)
    case, h, _ = generate(WARMUP, "switch", "direct", "cancel")
    writer = dict(writer="W50", drops=draws(WARMUP, h))
    job, results = run_job(case, h, "512-10", writer, count, encode, meaning, list(ARMS))
    failed = [r for r in results if "error" in r]
    if "write_error" in job or failed:
        raise RuntimeError(("warm-up failed", job.get("write_error"), failed[:1]))
    return count, encode, meaning


def verify(root, manifest, size):
    from src.infinito3 import adaptive_context

    config = json.loads(manifest.read_bytes())
    cache = Path(os.environ["S1_MODEL_CACHE"])
    folder = Path(os.environ["S5_RANKER"])
    for base, group in [(Path("."), "code"), (cache, "models"), (folder, "ranker")]:
        for name, expected in config[group].items():
            if digest(base / name) != expected:
                raise ValueError(name)
    for name in ("histories.json", "writer.json"):
        if digest(root / name) != config["inputs"][name]:
            raise ValueError("changed " + name)
    if adaptive_context.fingerprint(folder) != config["fingerprint"] or not adaptive_context.enabled():
        raise ValueError("ranker fingerprint or flag")
    cases = json.loads((root / "histories.json").read_bytes())
    writers = json.loads((root / "writer.json").read_bytes())
    if len(cases) != size or set(writers) != set(cases) or config["order"] != ORDER:
        raise ValueError("wrong schedule")
    return cases, writers


def run(root, manifest):
    cases, writers = verify(root, manifest, 360)
    count, encode, meaning = models(os.environ["S5_RANKER"])
    execute(cases, writers, root, count, encode, meaning)


def load(root):
    runs = {}
    for line in (root / "runs.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["case"], r["condition"], r["arm"]
        if key in runs or key[1] not in CONDITIONS or key[2] not in ARMS:
            raise ValueError(("duplicate or unknown attempt", key))
        runs[key] = r
    return runs


def load_writes(root):
    writes = {}
    for line in (root / "writes.jsonl").read_text(encoding="utf8").splitlines():
        w = json.loads(line)
        key = w["case"], w["condition"]
        if key in writes or key[1] not in CONDITIONS:
            raise ValueError(("duplicate or unknown job", key))
        writes[key] = w
    return writes


def c_differs(runs, keys):
    """Snapshots where C's packet, IDs or tokens differ from C0's, or either is missing or failed."""
    found = []
    for key in keys:
        c, c0 = runs.get((*key, "C"), {}), runs.get((*key, "C0"), {})
        if "error" in c or "error" in c0 or not c or not c0 or any(c.get(f) != c0.get(f) for f in SAME):
            found.append(key)
    return found


def dev(root):
    """DEV only: execute everything, then C = C0 on every snapshot, every write as intended and every cache row
    exact. No success is computed."""
    cases = json.loads((root / "histories.json").read_bytes())
    writers = json.loads((root / "writer.json").read_bytes())
    count, encode, meaning = models(os.environ["S5_RANKER"])
    execute(cases, writers, root, count, encode, meaning, exact=True)
    runs, writes = load(root), load_writes(root)
    keys = [(k, c) for k in sorted(cases) for c in CONDITIONS]
    failed = [w for w in writes.values() if "write_error" in w]
    print("jobs", len(writes), "write errors", len(failed), failed[:1], flush=True)
    print("merges", sum(w["account"]["merges"] for w in writes.values() if "account" in w),
          "refused", sum(len(w["account"]["refused"]) for w in writes.values() if "account" in w), flush=True)
    errors = [(r["case"], r["condition"], r["arm"], r["error"]) for r in runs.values() if "error" in r]
    print("attempt errors", len(errors), errors[:3], flush=True)
    differ = c_differs(runs, keys)
    print("C = C0 on", len(keys) - len(differ), "of", len(keys), "snapshots", flush=True)
    if failed or errors or differ or len(runs) != len(keys) * len(ARMS):
        raise AssertionError("DEV failed")


def server_check(root):
    """DEV only: on every DEV snapshot, the real recall tool of a test server, with a private address (no views,
    no guidelines), gives M's recall answer unchanged."""
    import socket
    import threading

    import anyio
    import uvicorn
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from src.infinito3.mcp_server import AgentMemory
    from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
    from src.infinito3.remote import People, SealedMemories, build_app
    from src.infinito3.remote_client import HOOK_MEMORIES, QUERY_CHARS

    os.environ["INFINITO_EMBEDDINGS"] = os.environ["S5_RANKER"]
    cases = json.loads((root / "histories.json").read_bytes())
    writers = json.loads((root / "writer.json").read_bytes())
    meaning = ranker(os.environ["S5_RANKER"])
    compared = differ = 0
    with tempfile.TemporaryDirectory() as tmp:
        people = People(Path(tmp) / "people")
        sealed = SealedMemories(people)
        tokens, expected = {}, {}
        for n, (case, h) in enumerate(sorted(cases.items())):
            for condition in CONDITIONS:
                name = f"p{n}x{condition.replace('-', 'x')}"
                tokens[name] = people.add(name)
                ops, raw, _ = plan(case, h, condition)
                memory = fresh_memory(meaning)
                write_all(memory, ops, writers[case]["writer"], writers[case]["drops"], {})
                image = memory.store.to_bytes()
                memory.close()
                sealed.write(name, people.key(name, tokens[name]), image)
                local = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(image, HashEmbeddingProvider(256)),
                                    ranker=FreshRanker(meaning))
                expected[name] = (h["query"][:QUERY_CHARS], local.recall(h["query"][:QUERY_CHARS], HOOK_MEMORIES))
                local.close()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(build_app(people), host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.05)

        async def call(token, query):
            async with streamable_http_client(f"http://127.0.0.1:{port}/u/{token}/mcp") as (read_, write_):
                async with ClientSession(read_, write_) as client:
                    await client.initialize()
                    answer = await client.call_tool("recall", {"query": query, "limit": HOOK_MEMORIES})
                    return answer.content[0].text

        try:
            for name, (query, answer) in sorted(expected.items()):
                compared += 1
                differ += anyio.run(call, tokens[name], query) != answer
        finally:
            server.should_exit = True
            thread.join(timeout=10)
    print("recall tool = M's recall on", compared - differ, "of", compared, "snapshots", flush=True)
    if differ:
        raise AssertionError("the recall tool differs from M's recall")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "server":
        server_check(Path(sys.argv[2]))
    else:
        dev(Path(sys.argv[2]))
