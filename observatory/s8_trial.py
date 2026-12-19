"""Execute the frozen S8 schedule once (docs/ADAPTIVE_CONTEXT_S8_PROTOCOL.md). Labels are never read here.

C7, CS and CSI are `adaptive_context.select` with S7's defaults, with view="status", and with view="status" and
short ids, on the account S8's writer filled through `AgentMemory.remember`, sealed once and opened per attempt
through `SealedMemories.use`. M, M1, R and A are S7's, on that account. P and H are S5's arms on the evaluator's
labels, unchanged. S7's modules are reused unchanged; where they call S7's writer, this module has its own copy.
"""
import json
import os
import random
import site
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

if os.environ.get("S7_SITE"):  # cryptography, after the venv's own
    site.addsitedir(os.environ["S7_SITE"])

from observatory.adaptive_context_s1 import checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Packet
from observatory.s1_trial import digest
from observatory.s4_arms import _prefix
from observatory.s5_arms import mcp_route
from observatory.s5_arms import attempt as s5_attempt
from observatory.s5_histories import CONDITIONS, generate
from observatory.s5_reader import read
from observatory.s5_trial import ranker, snapshot
from observatory.s7_trial import Owners, first_message, fresh_memory, records
from observatory.s8_writer import check_active, draws, execute as write_all, plan

ORDER = 8191219
WARMUP = "public-warmup-S8"
ARMS = ("C7", "CS", "CSI", "M", "M1", "R", "A", "P", "H")
REAL = ("C7", "CS", "CSI", "M", "M1", "R", "A")
SELECTIONS = {"C7": dict(), "CS": dict(view="status"), "CSI": dict(view="status", ids="short")}
SAME = ("text", "ids", "tokens")


def select(arm, memory, query, count, use_cache=True):
    from src.infinito3 import adaptive_context

    return adaptive_context.select(memory.store, memory.ranker, query, count=count, prefix=_prefix(query),
                                   use_cache=use_cache, **SELECTIONS[arm])


def real_attempt(arm, memory, *, account, query, count, encode):
    """One arm on the opened account. Returns (packet, extra)."""
    if arm in SELECTIONS:
        found = select(arm, memory, query, count)
        extra = dict(status=list(found.status), projects=list(found.projects), resolved_by=found.resolved_by,
                     **found.split)
        if found.aliases:
            extra["aliases"] = found.aliases
        return Packet(found.rendered, found.tokens, found.ids), extra
    if arm == "M":
        return mcp_route((memory.store, memory.ranker), query=query, count=count), {}
    if arm == "M1":
        packet, limit = first_message(memory.store, memory.ranker, query=query, count=count)
        return packet, dict(pending_limit=limit)
    rows, cutoff = records(memory.store, account)
    return retrieve(rows, account=account, cutoff=cutoff, query=query, arm=arm, count=count, encode=encode,
                    database=None), {}


def write_account(meaning, ops, level, drops, raw, sealed, name, key, exact=False):
    """S7's write_account with S8's writer: the writer on a fresh account, then one seal. Returns the job's write
    record and the ID map."""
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
    """The job's writes, in order, each timed: the label checkpoint, the account, the second account."""
    start = time.perf_counter()
    checkpoint(db, rows, case, h["cutoff"], save=True)
    write_ms = (time.perf_counter() - start) * 1000
    ops, raw, foreign = plan(case, h, condition)
    level, drops = writer["writer"], writer["drops"]
    job = dict(case=case, condition=condition, writer=level, write_ms=write_ms)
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
                        if exact and arm in SELECTIONS:  # after the timed part: DEV's uncached comparison
                            again = select(arm, memory, h["query"], count, use_cache=False)
                            extra["uncached_same"] = (again.rendered, again.ids, again.tokens) == (
                                packet.rendered, packet.ids, packet.tokens)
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


def named(run):
    """Whether C7 matched its projects by a name in the query: the snapshots where CS must equal C7."""
    return run.get("resolved_by") == "name"


def cs_differs(runs, keys):
    """Snapshots whose query names a tagged project where CS's packet, IDs or tokens differ from C7's, or where
    either is missing or failed, or where the two disagree on whether the query names one."""
    found = []
    for key in keys:
        c7, cs = runs.get((*key, "C7"), {}), runs.get((*key, "CS"), {})
        if "error" in c7 or "error" in cs or not c7 or not cs or named(c7) != named(cs):
            found.append(key)
        elif named(c7) and any(c7.get(f) != cs.get(f) for f in SAME):
            found.append(key)
    return found


def short_ids_bad(run, active):
    """CSI's short ids that are not a unique prefix, of at least 8 characters, of an active memory's id, or that
    do not map one to one onto the packet's ids."""
    from src.infinito3.adaptive_context import SHORT_ID

    aliases = run.get("aliases", {})
    bad = sum(len(s) < min(SHORT_ID, len(f)) or not f.startswith(s) or f not in active
              or sum(a.startswith(s) for a in active) != 1 for s, f in aliases.items())
    bad += sorted(aliases.values()) != sorted(run.get("ids", []))
    bad += len(set(aliases.values())) != len(aliases)
    return bad


def dev(root):
    """DEV only: execute everything, then every write as intended, every cache row exact, each C equal with and
    without the cache, CS equal to C7 where the query names a tagged project, and every short id unique and mapped.
    No success is computed."""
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
    kinds = {}
    for w in writes.values():
        for e in w.get("account", {}).get("log", []):
            kinds[e[1]] = kinds.get(e[1], 0) + 1
    print("operations", kinds, flush=True)
    errors = [(r["case"], r["condition"], r["arm"], r["error"]) for r in runs.values() if "error" in r]
    print("attempt errors", len(errors), errors[:3], flush=True)
    uncached = [(k, a) for k in keys for a in SELECTIONS if not runs.get((*k, a), {}).get("uncached_same")]
    print("each C equal with and without the cache on", len(keys) * len(SELECTIONS) - len(uncached), "of",
          len(keys) * len(SELECTIONS), flush=True)
    differ = cs_differs(runs, keys)
    print("CS = C7 where the query names a tagged project:", sum(named(runs.get((*k, "C7"), {})) for k in keys),
          "named snapshots,", len(differ), "differ", flush=True)
    bad = sum(short_ids_bad(runs[(*k, "CSI")], set(writes[k]["raw"])) for k in keys
              if (*k, "CSI") in runs and "error" not in runs[(*k, "CSI")] and "raw" in writes[k])
    print("short-id faults", bad, flush=True)
    if failed or errors or uncached or differ or bad or len(runs) != len(keys) * len(ARMS):
        raise AssertionError("DEV failed")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        dev(Path(sys.argv[2]))
