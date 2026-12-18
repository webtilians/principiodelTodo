"""S7 writer: what a writing assistant gives `AgentMemory.remember` for each generator record, by the policy fixed
in docs/ADAPTIVE_CONTEXT_S7_PROTOCOL.md. No arm or model imports.

S5's generator and reader are unchanged. This module adds the writer level of each history (W100 or W50), the
writer's draws from the history's secret seed, and the plan and execution of the writes and forgets.
"""
import json
import random
import re
import secrets
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from observatory.adaptive_context_v1 import Record, _visible
from observatory.s5_histories import (ADMIN, CITES, CROSS, IDENTITY, PHASES, RELATED, STAGE, VERBS, check,
                                      design, dev_design, generate, rows_for, write)
from observatory.s5_reader import CANCEL, PRIORITY

WRITERS = ("W100", "W50")
# What remember answers when the secrets filter refuses a text. DEV found generator notes it takes for an IBAN
# ("revisión cd86f9a8 sin novedades" passes the check sum): such a write is logged as refused and left out.
REFUSED = "Not stored: it looks like"
DRAWS = "S7-writer:"
EPOCH = date(2026, 1, 1)
NOT_WRITTEN = ("work", "summary")


def _alternatives(words):
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


def _template(text):
    pattern = re.escape(text)
    for key, part in (("p", r"\w+"), ("t", r"\w+"), ("r", r"[0-9a-f]{8}")):
        pattern = pattern.replace(re.escape("{" + key + "}"), part)
    return pattern


SERIES = r"serie [0-9a-f]{8}"
NOTE = r"Día \d+, proyecto \w+\. "
# Every record text falls in exactly one row, by its template.
TEMPLATES = (
    ("action", "pending", re.compile(rf"^{NOTE}(?:{_alternatives(VERBS)}): .+, {SERIES}\."
                                     rf"(?:{_template(CROSS)})?$")),
    ("closing", "decision", re.compile(rf"^{NOTE}(?:{_alternatives(CANCEL + PRIORITY)}): (?:.+, )?{SERIES}\.$")),
    ("status", "fact", re.compile(rf"^{NOTE}(?:{_alternatives((STAGE,) + tuple('Fase de ' + p for p in PHASES))})"
                                  r"\.$")),
    ("admin", "fact", re.compile("^(?:" + "|".join(_template(t) for t in ADMIN + RELATED + (CITES,)) + ")$")),
    ("identity", None, re.compile("^" + re.escape(IDENTITY) + "$")),
)


def template_of(text):
    """(row, kind) for a record text; an error unless exactly one row matches."""
    found = [(name, kind) for name, kind, pattern in TEMPLATES if pattern.match(text)]
    if len(found) != 1:
        raise ValueError(("not exactly one writer row", text, [n for n, _ in found]))
    return found[0]


def writable(r):
    """A record a writing assistant could have been told: not an evaluator note, not a derived one."""
    return r["layer"] not in NOT_WRITTEN and not r["sources"]


def pools(history):
    """Every record of the history, in pool order: core, target noise, other-project noise."""
    yield from history["core"]
    for group in history["target_noise"] + history["other_noise"]:
        yield from group


def draws(seed, history):
    """W50's draws: for each writable work record, in pool order, whether it loses its project and its kind."""
    rng = random.Random(DRAWS + seed)
    return {r["id"]: [rng.random() < 0.5, rng.random() < 0.5]
            for r in pools(history) if writable(r) and r["text"] != IDENTITY}


def writer_levels(plan, dev=False):
    """The writer level of each slot. DEV alternates. Main alternates within each level x stratum cell of 20, and
    within it separately for each override value, so that the writer level is not confounded with the override
    slot (S5's slots repeat plain, cancel, plain, reprioritize): plain and cancel start with W100,
    reprioritize with W50. Each cell gets 10 of each."""
    if dev:
        return [WRITERS[i % 2] for i in range(len(plan))]
    seen, levels = {}, []
    for slot in plan:
        key = slot["level"], slot["stratum"], slot["override"]
        k = seen.get(key, 0)
        seen[key] = k + 1
        levels.append(WRITERS[(k + (slot["override"] == "reprioritize")) % 2])
    for level in {s["level"] for s in plan}:
        for stratum in {s["stratum"] for s in plan}:
            cell = [w for s, w in zip(plan, levels) if (s["level"], s["stratum"]) == (level, stratum)]
            assert cell.count("W100") == cell.count("W50") == 10, (level, stratum)
    return levels


def create(root, priors, dev=False):
    """S5's `create` with fresh seeds, plus writer.json: each history's writer level and draws.
    priors: directories whose seeds.json and labels.json must not be reused."""
    root.mkdir(exist_ok=False)
    used, previous = set(), set()
    for prior in priors:
        prior = Path(prior)
        used |= set(json.loads((prior / "seeds.json").read_bytes()))
        if (prior / "labels.json").exists():
            previous |= set(json.loads((prior / "labels.json").read_bytes()))
    plan = dev_design() if dev else design()
    levels = writer_levels(plan, dev)
    cases, labels, seeds, writer = {}, {}, [], {}
    for slot, level in zip(plan, levels):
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


def said(day):
    return (EPOCH + timedelta(days=day)).isoformat()


def call(r, level, drops):
    """The arguments a writing assistant gives remember for record r."""
    _, kind = template_of(r.text)
    if kind is None:
        return dict(statement=r.text)
    project = r.topic
    if level == "W50":
        lose_project, lose_kind = drops[r.id]
        project = None if lose_project else project
        kind = None if lose_kind else kind
    return dict(statement=r.text, kind=kind, project=project, date=said(r.event))


def plan(case, history, condition):
    """The job's writes and forgets for the account, in order, and the second account's record.

    Written: every record visible at the cutoff with no sources (the raw records), and every revoked one, which is
    forgotten on the next day. The cross-account record goes to the second account. Not written: records known or
    dated after the cutoff, work notes, summaries, and foreign or cyclic notes."""
    rows = [Record(**r) for r in rows_for(history, condition)]
    cutoff = history["cutoff"]
    visible = _visible(rows, case, cutoff)
    raw = [r for r in visible.values() if not r.sources]
    revoked = [r for r in rows if r.account == case and not r.active and r.layer not in NOT_WRITTEN
               and not r.sources and max(r.event, r.known) <= cutoff]
    foreign = [r for r in rows if r.account != case and r.layer not in NOT_WRITTEN and not r.sources]
    chosen = {r.id for r in raw + revoked + foreign}
    for r in rows:
        if r.id not in chosen:
            assert (r.layer in NOT_WRITTEN or r.sources or max(r.event, r.known) > cutoff), r
    assert len(foreign) == 1 and 1 <= len(revoked) <= 2 and len(chosen) == len(raw) + len(revoked) + 1
    ops = [(r.known, r.event, r.id, 0, "write", r) for r in raw + revoked]
    ops += [(r.known + 1, r.event, r.id, 1, "forget", r) for r in revoked]
    ops.sort(key=lambda o: o[:4])
    return [(op, r) for *_, op, r in ops], raw, foreign[0]


def _active(store):
    return store._conn.execute("SELECT COUNT(*) FROM memories WHERE status = 'active'").fetchone()[0]


def execute(memory, ops, level, drops, mapping=None):
    """Apply the writes and forgets to an AgentMemory, each timed. Returns the log: one entry per operation, with
    the generator ID, the operation (write, refused or forget), the memory ID, whether it merged into an earlier
    memory, its milliseconds and, for a new memory, the cache's part. A write the secrets filter refuses changes
    nothing and is logged as refused. Raises if anything else is not as intended."""
    mapping = {} if mapping is None else mapping
    log = []
    writer = memory.store.on_insert
    for op, r in ops:
        before = _active(memory.store)
        if op == "write":
            if writer is not None:
                writer.last_ms = None
            start = time.perf_counter()
            answer = memory.remember(**call(r, level, drops))
            ms = (time.perf_counter() - start) * 1000
            if answer.startswith(REFUSED) and _active(memory.store) == before:
                if writer is not None and writer.last_ms is not None:
                    raise AssertionError(("a cache row for a refused write", r.id))
                log.append([r.id, "refused", None, 0, ms, None])
                continue
            if not answer.startswith("Remembered as ") or "replaces an earlier value" in answer:
                raise AssertionError(("write not accepted as intended", r.id, answer[:120]))
            memory_id = answer.split()[2].rstrip(".")
            stored = memory.store.get(memory_id)
            if stored is None or stored.content != r.text:
                raise AssertionError(("stored content differs", r.id))
            merged = memory_id in mapping.values()
            if _active(memory.store) != before + (not merged):
                raise AssertionError(("unexpected change in the active memories", r.id))
            cache = None if writer is None else writer.last_ms
            if writer is not None and (cache is None) != merged:
                raise AssertionError(("cache row not written with its memory", r.id))
            mapping[r.id] = memory_id
            log.append([r.id, "write", memory_id, int(merged), ms, cache])
        else:
            memory_id = mapping.get(r.id)
            if memory_id is None or list(mapping.values()).count(memory_id) != 1:
                raise AssertionError(("a forgotten memory was merged", r.id))
            start = time.perf_counter()
            answer = memory.forget([memory_id])
            ms = (time.perf_counter() - start) * 1000
            if (not answer.startswith("Deleted 1 memories") or memory.store.get(memory_id) is not None
                    or _active(memory.store) != before - 1):
                raise AssertionError(("forget did not delete exactly its memory", r.id, answer[:80]))
            log.append([r.id, "forget", memory_id, 0, ms, None])
    return log


def check_active(store, raw, mapping, refused=()):
    """The account's active memories equal the visible raw records, by ID map and text, beyond logged merges and
    refusals. Returns the number of merges."""
    if {r.id for r in raw if r.id not in mapping} != set(refused):
        raise AssertionError("a raw record neither written nor logged as refused")
    kept = [r for r in raw if r.id in mapping]
    active = {r.id: r.content for r in store.all()}
    expected = {mapping[r.id] for r in kept}
    if set(active) != expected:
        raise AssertionError(("active memories differ from the raw records",
                              len(set(active) - expected), len(expected - set(active))))
    for r in kept:
        if active[mapping[r.id]] != r.text:
            raise AssertionError(("text differs", r.id))
    return len(kept) - len(expected)


if __name__ == "__main__":
    create(Path(sys.argv[1]), sys.argv[3:], dev=sys.argv[2] == "dev")
