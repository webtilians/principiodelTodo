"""S8 writer: S7's writer (observatory/s7_writer.py, unchanged) with the one change fixed in
docs/ADAPTIVE_CONTEXT_S8_PROTOCOL.md: status notes get kind "status" instead of "fact". W50's draws come from
"S8-writer:" plus the history's secret seed. No arm or model imports.
"""
import json
import random
import secrets
import sys
import time
from pathlib import Path

from observatory.s5_histories import IDENTITY, check, design, dev_design, generate, write
from observatory.s7_writer import (REFUSED, WRITERS, _active, check_active, plan, pools, said, template_of,
                                   writable, writer_levels)

DRAWS = "S8-writer:"
STATUS = "status"
__all__ = ["DRAWS", "STATUS", "WRITERS", "call", "check_active", "create", "draws", "execute", "plan"]


def draws(seed, history):
    """W50's draws: for each writable work record, in pool order, whether it loses its project and its kind."""
    rng = random.Random(DRAWS + seed)
    return {r["id"]: [rng.random() < 0.5, rng.random() < 0.5]
            for r in pools(history) if writable(r) and r["text"] != IDENTITY}


def call(r, level, drops):
    """The arguments a writing assistant gives remember for record r: S7's, with status notes of kind status."""
    row, kind = template_of(r.text)
    if kind is None:
        return dict(statement=r.text)
    if row == "status":
        kind = STATUS
    project = r.topic
    if level == "W50":
        lose_project, lose_kind = drops[r.id]
        project = None if lose_project else project
        kind = None if lose_kind else kind
    return dict(statement=r.text, kind=kind, project=project, date=said(r.event))


def create(root, priors, dev=False):
    """S7's `create` with S8's draws: fresh seeds, plus writer.json with each history's writer level and draws.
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


def execute(memory, ops, level, drops, mapping=None):
    """S7's execution of the writes and forgets, each timed, with S8's call. Returns the log: one entry per
    operation, with the generator ID, the operation (write, refused or forget), the memory ID, whether it merged
    into an earlier memory, its milliseconds and, for a new memory, the cache's part. A write the secrets filter
    refuses changes nothing and is logged as refused. Raises if anything else is not as intended, or if a stored
    memory's kind is not the one given."""
    mapping = {} if mapping is None else mapping
    log = []
    writer = memory.store.on_insert
    for op, r in ops:
        before = _active(memory.store)
        if op == "write":
            if writer is not None:
                writer.last_ms = None
            args = call(r, level, drops)
            start = time.perf_counter()
            answer = memory.remember(**args)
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
            if not merged and (stored.metadata.get("kind") or None) != args.get("kind"):
                raise AssertionError(("stored kind differs", r.id))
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


if __name__ == "__main__":
    create(Path(sys.argv[1]), sys.argv[3:], dev=sys.argv[2] == "dev")
