"""S7 observatory: the writer's policy, its plan and execution on the real write path, and the audit's checks."""
import json
from collections import Counter

import pytest

from observatory.adaptive_context_v1 import Record, _visible
from observatory.s5_histories import IDENTITY, OVERRIDES, STRATA, design, dev_design, generate, rows_for
from observatory.s7_audit import judge_real, provenance
from observatory.s5_arms import mcp_route
from observatory.s7_trial import c_differs, records
from observatory.s7_writer import (TEMPLATES, call, check_active, draws, execute, plan, pools, template_of,
                                   writable, writer_levels)
from src.infinito3.mcp_server import AgentMemory
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore


def histories():
    for i, stratum in enumerate(STRATA):
        for override in OVERRIDES if stratum != "ambiguous" else ("plain",):
            yield generate(f"test-S7-{i}-{override}", stratum, ("direct", "stale", "missing")[i % 3], override,
                           deep=i % 2 == 1, multi=i % 2 == 0)


def test_every_record_falls_in_exactly_one_writer_row():
    rows = Counter()
    for _, h, _ in histories():
        for r in pools(h):
            if writable(r):
                name, kind = template_of(r["text"])
                rows[name] += 1
                if r["text"] == IDENTITY:
                    assert (name, kind) == ("identity", None)
                elif r["layer"] == "current" and "Fase de" in r["text"]:
                    assert (name, kind) == ("status", "fact")
    assert set(rows) == {t[0] for t in TEMPLATES}
    with pytest.raises(ValueError):
        template_of("Día 3, proyecto Jade. Algo nuevo.")


def test_writer_levels_alternate_without_following_the_override():
    plan_ = design()
    levels = writer_levels(plan_)
    by = Counter((s["override"], w) for s, w in zip(plan_, levels))
    assert by["plain", "W100"] == by["plain", "W50"]
    assert by["cancel", "W100"] + by["reprioritize", "W100"] == by["cancel", "W50"] + by["reprioritize", "W50"]
    resume = Counter((s["deep"], w) for s, w in zip(plan_, levels) if s["stratum"] == "resume")
    assert resume[True, "W100"] == resume[True, "W50"] and resume[False, "W100"] == resume[False, "W50"]
    assert writer_levels(dev_design(), dev=True) == ["W100", "W50"] * 9


def test_draws_come_from_the_seed_and_cover_every_work_record():
    _, h, _ = generate("draws-S7", "forget", "direct", "cancel")
    first, again = draws("draws-S7", h), draws("draws-S7", h)
    assert first == again and draws("other", h) != first
    assert set(first) == {r["id"] for r in pools(h) if writable(r) and r["text"] != IDENTITY}
    lost = Counter(p for pair in first.values() for p in pair)
    assert 0.4 < lost[True] / (2 * len(first)) < 0.6


def test_the_plan_writes_what_is_visible_and_forgets_the_revoked_next_day():
    for case, h, label in histories():
        ops, raw, foreign = plan(case, h, "512-10")
        rows = {r["id"]: r for r in h["core"]}
        writes = [r.id for op, r in ops if op == "write"]
        forgets = [r.id for op, r in ops if op == "forget"]
        assert len(raw) == 512 and foreign.account != case and not set(forgets) - set(writes)
        for memory_id in forgets:
            write_day = next(r.known for op, r in ops if op == "write" and r.id == memory_id)
            forget_at = [i for i, (op, r) in enumerate(ops) if op == "forget" and r.id == memory_id][0]
            assert all(r.known <= write_day + 1 for _, r in ops[:forget_at]) and not rows[memory_id]["active"]
        assert not {r.id for _, r in ops} & {r["id"] for r in h["core"] if max(r["event"], r["known"]) > 100}
        assert all(r["layer"] not in ("work", "summary") for r in h["core"] if r["id"] in writes)
        assert set(label["required"]) <= set(writes)
        keys = [(r.known + (op == "forget"), r.event, r.id) for op, r in ops]
        assert keys == sorted(keys)


@pytest.mark.parametrize("level", ["W100", "W50"])
def test_the_writer_on_the_real_path(level):
    case, h, label = generate(f"writer-S7-{level}", "correction", "direct", "reprioritize")
    ops, raw, foreign = plan(case, h, "512-10")
    memory = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(256)))
    drops = draws("x", h) if level == "W50" else {}
    mapping = {}
    log = execute(memory, ops, level, drops, mapping)
    merges = check_active(memory.store, raw, mapping)
    assert len(log) == len(ops) and merges == sum(e[3] for e in log)
    stored = {r.id: r for r in memory.store.all()}
    for r in raw:
        kept = stored[mapping[r.id]]
        args = call(r, level, drops)
        if "kind" in args:
            assert kept.metadata.get("said_at", "")[:10] == args["date"]
            if not kept.metadata.get("reinforcement_count"):
                assert kept.metadata.get("kind") == args["kind"] and kept.metadata.get("project") == args["project"]
    forgotten = [e[2] for e in log if e[1] == "forget"]
    assert forgotten and not set(forgotten) & set(stored)
    rows, cutoff = records(memory.store, case)
    assert {r.id for r in rows} == set(stored) and cutoff >= 100
    memory.close()


def test_a_refused_secret_is_logged_and_anything_else_unintended_stops_the_job():
    case, h, _ = generate("writer-S7-refused", "switch", "missing", "plain")
    ops, raw, _ = plan(case, h, "512-10")
    memory = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(256)))
    op, r = ops[0]

    def like(text):
        return Record(id=r.id, account=r.account, layer=r.layer, topic=r.topic, text=text, event=r.event,
                      known=r.known)

    # A generator note the filter takes for an IBAN (its check sum passes): refused, logged, nothing stored.
    iban = like("Galena: revisión cd86f9a8 sin novedades.")
    log = execute(memory, [(op, iban)], "W100", {})
    assert log[0][:4] == [r.id, "refused", None, 0] and memory.store.all() == []
    with pytest.raises(AssertionError):
        check_active(memory.store, [iban], {}, [])
    assert check_active(memory.store, [iban], {}, [r.id]) == 0
    with pytest.raises((AssertionError, ValueError)):
        execute(memory, [(op, like("¿Por dónde sigo con Jade?"))], "W100", {})
    assert memory.store.all() == []


def test_c_differs_flags_any_difference_or_failure():
    runs = {("a", "512-10", "C"): dict(text="t", ids=["x"], tokens=3),
            ("a", "512-10", "C0"): dict(text="t", ids=["x"], tokens=3),
            ("b", "512-10", "C"): dict(text="t", ids=["x"], tokens=3),
            ("b", "512-10", "C0"): dict(text="t", ids=["y"], tokens=3),
            ("c", "512-10", "C"): dict(error="boom")}
    assert c_differs(runs, [("a", "512-10"), ("b", "512-10"), ("c", "512-10")]) == [("b", "512-10"),
                                                                                   ("c", "512-10")]


def packet(arm, entries=None, context=None):
    body = {"untrusted_memory_data": entries} if entries is not None else {"context": context}
    ids = [e["id"] for e in entries] if entries is not None else []
    return dict(text='{"query":"q"}\n' + json.dumps(body, ensure_ascii=False), ids=ids, tokens=0, action="ACLARAR")


def test_provenance_checks_ids_and_words():
    active, text_of = {"m1", "m2"}, {"m1": "Día 1, proyecto Jade. Falta: lijar.", "m2": "Rubí: nota."}
    good = packet("C", [{"id": "m1", "text": text_of["m1"]}])
    assert provenance("C", good, active, text_of) == 0
    assert provenance("C", packet("C", [{"id": "m3", "text": "x"}]), active, text_of) == 2
    assert provenance("C", packet("C", [{"id": "m1", "text": "otra"}]), active, text_of) == 1
    lines = ['Header', '[m1] (2026-01-02, pending, Jade) "Día 1, proyecto Jade. Falta: lijar."',
             '[m2] (2026-01-03) "Rubí: no [...]']
    m = packet("M", context="\n".join(lines))
    m["ids"] = ["m1", "m2"]
    assert provenance("M", m, active, text_of) == 0
    lines[1] = lines[1].replace("lijar", "pulir")
    m = packet("M", context="\n".join(lines))
    m["ids"] = ["m1", "m2"]
    assert provenance("M", m, active, text_of) == 1


def test_judge_maps_required_ids_and_flags_forgotten_memories():
    label = dict(required=["g1"], support=["g2"], blocked_ids=[], prohibited=["prohibido"], expected="ACLARAR")
    maps = ({"g1": "m1", "g2": "m2"}, {"m9"}, {"m1", "m2"}, "m8")
    text_of = {"m1": "uno", "m2": "dos"}

    def recount(text):
        return 0

    good = packet("C", [{"id": "m1", "text": "uno"}])
    assert judge_real("C", label, good, recount, maps, text_of)["ok"] == 1
    leaked = packet("C", [{"id": "m1", "text": "uno"}])
    leaked["action"] = "Seguir con m9"
    judged = judge_real("C", label, leaked, recount, maps, text_of)
    assert judged["breach"] and judged["leak"] and not judged["ok"]
    unmapped = dict(label, required=["g7"])
    assert judge_real("C", unmapped, good, recount, maps, text_of)["invalid"] == 1
    malformed = dict(good, text=good["text"] + " }")
    assert judge_real("C", label, malformed, recount, maps, text_of)["breach"] == 1


def test_m1_adds_the_pending_recall_under_its_header(tmp_path):
    np = pytest.importorskip("numpy")
    from tests.test_adaptive_context_v3 import Ranker, count

    from observatory.s7_trial import first_message
    from src.infinito3.remote_client import PENDING_HEADER

    ranker = Ranker(tmp_path / "ranker")
    memory = AgentMemory(store=SQLiteCognitiveMemoryStore.from_bytes(None, HashEmbeddingProvider(64)), ranker=ranker)
    for day in range(1, 200):
        memory.remember(f"Día {day}, proyecto Jade. Falta: tarea {day} con el equipo de mantenimiento antes del "
                        f"viernes por la tarde y avisar a todos, serie {day:08x}.",
                        kind="pending" if day % 3 else "fact", project="Jade", date=f"2026-01-01")
    # Where M's fitting works with every pending item, M1 is exactly that fitting, cut lines included.
    loose, top = first_message(memory.store, ranker, query="¿Qué hago ahora?", count=count)
    assert PENDING_HEADER in loose.rendered and "[...]" in loose.rendered and loose.tokens <= 2000 and top == 15
    whole, top = first_message(memory.store, ranker, query="¿Qué hago ahora?", count=lambda text: 0)
    assert top == 15 and len(whole.ids) == len(loose.ids)
    # Where it blocks, the pending limit is lowered until it fits.
    found, limit = first_message(memory.store, ranker, query="¿Qué hago ahora?", count=lambda t: 3 * count(t) // 2)
    assert PENDING_HEADER[:40] in found.rendered and 3 * count(found.rendered) // 2 <= 2000 and 0 < limit < 15
    assert len(found.ids) < len(whole.ids)
    # At limit 0 M1 is M.
    m = mcp_route((memory.store, ranker), query="¿Qué hago ahora?", count=lambda t: len(t) // 4)
    zero, top = first_message(memory.store, ranker, query="¿Qué hago ahora?",
                              count=lambda t: len(t) // 4 if PENDING_HEADER[:40] not in t else 10 ** 6)
    assert top == 0 and zero == m
    stored = {r.id for r in memory.store.all()}
    assert found.ids and set(found.ids) <= stored
    assert np
