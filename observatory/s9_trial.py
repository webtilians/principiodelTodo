"""Execute the frozen S9 schedule, Part B, once (docs/ADAPTIVE_CONTEXT_S9_PROTOCOL.md). Labels are never read here.

C8 is `adaptive_context.select(view="status", ids="short")`, S8's CSI, and CT is the same with tags="complete", on
the account S8's writer fills through `AgentMemory.remember`, sealed once and opened per attempt through
`SealedMemories.use`. M, M1 and R are S7's, on that account; P and H are S5's arms on the evaluator's labels,
unchanged. S8's writer is unchanged; W50's draws come from "S9-writer:" plus the history's secret seed, so this module
has its own copy of `draws` and `create`. S5-S8 modules are reused unchanged.
"""
import json
import os
import random
import secrets
import site
import sys
import tempfile
import time
from pathlib import Path

if os.environ.get("S7_SITE"):  # cryptography, after the venv's own
    site.addsitedir(os.environ["S7_SITE"])

from observatory.adaptive_context_s1 import local_models, retrieve
from observatory.adaptive_context_v1 import Packet
from observatory.s1_trial import digest
from observatory.s4_arms import _prefix
from observatory.s5_arms import attempt as s5_attempt
from observatory.s5_arms import mcp_route
from observatory.s5_histories import CONDITIONS, IDENTITY, check, design, dev_design, generate, write
from observatory.s5_reader import read
from observatory.s5_trial import ranker, snapshot
from observatory.s7_trial import Owners, first_message, records
from observatory.s7_writer import pools, template_of, writable, writer_levels
from observatory.s8_trial import load_writes, prepare, short_ids_bad
from observatory.s8_writer import STATUS

ORDER = 9191219
WARMUP = "public-warmup-S9"
DRAWS = "S9-writer:"
ARMS = ("C8", "CT", "M", "M1", "R", "P", "H")
REAL = ("C8", "CT", "M", "M1", "R")
SELECTIONS = {"C8": dict(view="status", ids="short"), "CT": dict(view="status", ids="short", tags="complete")}
SAME = ("text", "ids", "tokens")
FIELDS = ("project", "kind")


def draws(seed, history):
    """S8's draws, from "S9-writer:": for each writable work record, in pool order, whether it loses its project and
    its kind."""
    rng = random.Random(DRAWS + seed)
    return {r["id"]: [rng.random() < 0.5, rng.random() < 0.5]
            for r in pools(history) if writable(r) and r["text"] != IDENTITY}


def create(root, priors, dev=False):
    """S8's `create` with S9's draws: fresh seeds, plus writer.json with each history's writer level and draws.
    priors: directories whose seeds.json and labels.json must not be reused."""
    root.mkdir(exist_ok=False)
    used, previous = set(), set()
    for prior in priors:
        prior = Path(prior)
        used |= set(json.loads((prior / "seeds.json").read_bytes()))
        if (prior / "labels.json").exists():
            previous |= set(json.loads((prior / "labels.json").read_bytes()))
    plan_ = dev_design() if dev else design()
    levels = writer_levels(plan_, dev)
    cases, labels, seeds, writer = {}, {}, [], {}
    for slot, level in zip(plan_, levels):
        seed = secrets.token_hex(32)
        assert seed not in used
        used.add(seed)
        seeds.append(seed)
        case, history, label = generate(seed, slot["stratum"], slot["link"], slot["override"],
                                        slot["deep"], slot["multi"])
        assert case not in previous and case not in cases
        label["level"] = slot["level"]
        label["writer"] = level
        check(case, history, label)
        for r in pools(history):
            if writable(r):
                template_of(r["text"])
        cases[case], labels[case] = history, label
        writer[case] = dict(writer=level, drops=draws(seed, history) if level == "W50" else {})
    assert len(cases) == (18 if dev else 360)
    for name, obj in (("histories", cases), ("labels", labels), ("seeds", seeds), ("writer", writer)):
        write(root / (name + ".json"), obj)


def select(arm, memory, query, count, use_cache=True):
    from src.infinito3 import adaptive_context

    return adaptive_context.select(memory.store, memory.ranker, query, count=count, prefix=_prefix(query),
                                   use_cache=use_cache, **SELECTIONS[arm])


def real_attempt(arm, memory, *, account, query, count, encode):
    """One arm on the opened account. Returns (packet, extra)."""
    if arm in SELECTIONS:
        found = select(arm, memory, query, count)
        extra = dict(status=list(found.status), projects=list(found.projects), resolved_by=found.resolved_by,
                     aliases=found.aliases, **found.split)
        if found.completed:
            extra["completed"] = found.completed
        return Packet(found.rendered, found.tokens, found.ids), extra
    if arm == "M":
        return mcp_route((memory.store, memory.ranker), query=query, count=count), {}
    if arm == "M1":
        packet, limit = first_message(memory.store, memory.ranker, query=query, count=count)
        return packet, dict(pending_limit=limit)
    rows, cutoff = records(memory.store, account)
    return retrieve(rows, account=account, cutoff=cutoff, query=query, arm=arm, count=count, encode=encode,
                    database=None), {}


def run_job(case, h, condition, writer, count, encode, meaning, arms, exact=False):
    """S8's job with S9's arms: the writes, then each arm once."""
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
                            extra["uncached_same"] = (again.rendered, again.ids, again.tokens, again.completed) == (
                                packet.rendered, packet.ids, packet.tokens, extra.get("completed", {}))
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


def named(run):
    """Whether the selection matched its projects by a name in the query."""
    return run.get("resolved_by") == "name"


def ct_differs(runs, keys, writers):
    """Snapshots where CT must equal C8 (a W100 history, or a query that names a tagged project) and its packet,
    IDs or tokens differ, or where either is missing or failed, or where the two disagree on whether the query names
    a project."""
    found = []
    for key in keys:
        c8, ct = runs.get((*key, "C8"), {}), runs.get((*key, "CT"), {})
        if "error" in c8 or "error" in ct or not c8 or not ct or named(c8) != named(ct):
            found.append(key)
        elif (writers[key[0]]["writer"] == "W100" or named(c8)) and any(c8.get(f) != ct.get(f) for f in SAME):
            found.append(key)
    return found


def first_writes(log):
    """Each memory's first write in a job's log: {memory id: generator id}. Its stored tags are that write's."""
    first = {}
    for gen, op, memory_id, merged, *_ in log:
        if op == "write" and not merged:
            first.setdefault(memory_id, gen)
    return first


def bad_completions(run, job, writer):
    """CT's completions on a memory whose stored field W50 did not drop: on a W100 history, on a memory not written
    from a W50 record, or for a field its record's draw kept."""
    first = first_writes(job.get("account", {}).get("log", []))
    bad = 0
    for memory_id, fields in run.get("completed", {}).items():
        gen = first.get(memory_id)
        drops = writer["drops"].get(gen) if writer["writer"] == "W50" else None
        for name in fields:
            bad += drops is None or name not in FIELDS or not drops[FIELDS.index(name)]
    return bad


def written_tags(history):
    """What S8's writer gives each writable record at W100: {generator id: (project, kind)}."""
    tags = {}
    for r in pools(history):
        if writable(r):
            row, kind = template_of(r["text"])
            tags[r["id"]] = (r["topic"] or None if kind else None,
                             STATUS if row == "status" and kind else kind)
    return tags


def dev(root):
    """DEV only: execute everything, then every write as intended, every cache row exact, C8 and CT each equal with
    and without the cache, CT equal to C8 on W100 histories and where the query names a tagged project, completions
    only where W50 dropped the field, and every short id unique and mapped. No success is computed."""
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
    print("C8 and CT each equal with and without the cache on", len(keys) * len(SELECTIONS) - len(uncached), "of",
          len(keys) * len(SELECTIONS), flush=True)
    differ = ct_differs(runs, keys, writers)
    must = sum(writers[k[0]]["writer"] == "W100" or named(runs.get((*k, "C8"), {})) for k in keys)
    print("CT = C8 where it must:", must, "snapshots,", len(differ), "differ", differ[:3], flush=True)
    bad = sum(short_ids_bad(runs[(*k, a)], set(writes[k]["raw"])) for k in keys for a in SELECTIONS
              if (*k, a) in runs and "error" not in runs[(*k, a)] and "raw" in writes[k])
    print("short-id faults", bad, flush=True)
    wrong = sum(bad_completions(runs.get((*k, "CT"), {}), writes[k], writers[k[0]]) for k in keys)
    done = [len(runs.get((*k, "CT"), {}).get("completed", {})) for k in keys]
    print("completions", sum(done), "on", sum(1 for d in done if d), "snapshots; outside dropped fields", wrong,
          flush=True)
    if failed or errors or uncached or differ or bad or wrong or len(runs) != len(keys) * len(ARMS):
        raise AssertionError("DEV failed")


if __name__ == "__main__":
    if sys.argv[1] == "create":
        create(Path(sys.argv[2]), sys.argv[4:], dev=sys.argv[3] == "dev")
    elif sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        dev(Path(sys.argv[2]))
