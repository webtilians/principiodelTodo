"""S5 generator, reader, fast packer, arms M/P/H and audit rules. Fixed test seeds only."""
import json
import os
import random
from collections import Counter, OrderedDict

import pytest

from observatory.adaptive_context_s1 import checkpoint, retrieve
from observatory.adaptive_context_v1 import Packet, Record, _words
from observatory.s4_histories import NAMES as S4_NAMES
from observatory.s4_histories import TASKS as S4_TASKS
from observatory.s4_histories import generate as s4_generate
from observatory.s4_histories import rows_for as s4_rows
from observatory.s4_reader import read as s4_read
from observatory.s5_arms import (ARMS, END, MID, PRETOKEN, FreshRanker, _json, attempt,
                                 fast_pack, hybrid, mcp_route, memory_store, project_fast,
                                 raw_records, render, resolve, slow_pack)
from observatory.s5_audit import judge, nearest, target_of
from observatory.s5_histories import (AMBIGUOUS, CONDITIONS, LEVELS, LINKS, NAMED, NAMES,
                                      OTHER_VERBS, OVERRIDES, QUERY_WORDS, SHARED_VERBS, STRATA,
                                      TASKS, TEMPLATE_WORDS, check, counts, design, dev_design,
                                      generate, rows_for)
from observatory.s5_reader import NEW_CANCEL, NEW_PRIORITY, decide, read
from observatory.s5_trial import snapshot


def history(stratum="switch", link="direct", override="plain", deep=False, multi=False,
            seed="unit"):
    return generate(f"{seed}-{stratum}-{link}-{override}-{deep}-{multi}", stratum, link,
                    override, deep, multi)


def packet(query, texts):
    body = json.dumps({"untrusted_memory_data": [{"text": t} for t in texts]}, ensure_ascii=False)
    return Packet(json.dumps({"query": query}) + "\n" + body, 0, ())


def test_wording_is_new_and_overlap_policy_holds():
    from observatory.s1_histories import NAMES as S1_NAMES

    assert len(set(NAMES)) == 30 and not set(NAMES) & (set(S1_NAMES) | set(S4_NAMES))
    assert not set(TASKS) & set(S4_TASKS)
    assert all(_words(v) & QUERY_WORDS for v in SHARED_VERBS)
    assert not any(_words(v) & QUERY_WORDS for v in OTHER_VERBS)
    assert not {n.casefold() for n in NAMES} & TEMPLATE_WORDS
    assert any(_words(v) & QUERY_WORDS for v in NEW_CANCEL)
    assert any(_words(v) & QUERY_WORDS for v in NEW_PRIORITY)
    resume = {"continúa", "continua", "seguimos", "continuamos", "retoma", "resume", "continue"}
    assert not any(_words(q) & resume for q in AMBIGUOUS + NAMED)


def test_design_matches_protocol():
    plan = design()
    assert len(plan) == 360
    for level, shares in LEVELS.items():
        for stratum in STRATA:
            block = [s for s in plan if s["level"] == level and s["stratum"] == stratum]
            assert len(block) == 20
            assert [sum(s["link"] == link for s in block) for link in LINKS] == list(shares)
            overrides = Counter(s["override"] for s in block)
            assert overrides == ({"plain": 20} if stratum == "ambiguous"
                                 else {"plain": 10, "cancel": 5, "reprioritize": 5})
            assert sum(s["deep"] for s in block) == (10 if stratum == "resume" else 0)
    assert design() == plan
    dev = dev_design()
    assert len(dev) == 18 and {(s["link"], s["override"]) for s in dev
                              if s["stratum"] != "ambiguous"} == {
        (link, o) for link in LINKS for o in OVERRIDES}


def test_counts_match_s4():
    assert [counts(c, 4) for c in CONDITIONS] == [(512, 47, 459), (512, 124, 382),
                                                  (512, 252, 254), (1024, 252, 766)]


@pytest.mark.parametrize("stratum", STRATA)
@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("override", OVERRIDES)
def test_generator_invariants_and_nesting(stratum, link, override):
    if stratum == "ambiguous" and override != "plain":
        pytest.skip("ambiguous tasks are plain")
    case, h, label = history(stratum, link, override, deep=stratum == "resume",
                             multi=link == "direct")
    check(case, h, label)
    target = target_of(h, label)
    ids = {c: {r["id"] for r in rows_for(h, c) if r["topic"] == target} for c in CONDITIONS}
    assert ids["512-10"] < ids["512-25"] < ids["512-50"] == ids["1024-25"]
    noise = [r for g in h["target_noise"] + h["other_noise"] for r in g]
    for verbs in (NEW_CANCEL, NEW_PRIORITY):
        assert any(f". {v}: " in r["text"] for r in noise if r["topic"] == target for v in verbs)
    # Resolution: named and resume queries resolve, ambiguous ones never do.
    rows, _ = snapshot(case, h, "512-25")
    assert bool(resolve(raw_records(rows, case, 100), h["query"])) == (stratum != "ambiguous")


def test_reader_new_verbs_and_s4_parity():
    q = "¿Qué me falta por hacer en Jade?"
    a = "Día 60, proyecto Jade. Falta: lijar la mesa, serie aa."
    b = "Día 63, proyecto Jade. Objetivo: pulir el suelo, serie bb."
    assert read(packet(q, [a, b]))["action"] == "pulir el suelo, serie bb"
    cancel = "Día 65, proyecto Jade. Ya no hace falta: pulir el suelo, serie bb."
    assert read(packet(q, [a, b, cancel]))["action"] == "lijar la mesa, serie aa"
    first = "Día 65, proyecto Jade. Pasa delante: serie aa."
    assert read(packet(q, [a, b, first]))["action"] == "lijar la mesa, serie aa"
    assert decide("x", []) == "ACLARAR"
    rng = random.Random(7)
    for stratum, override in (("switch", "cancel"), ("ambiguous", "plain"),
                              ("resume", "reprioritize"), ("distractors", "cancel")):
        case, h, _ = s4_generate(f"parity-{stratum}", stratum, "direct", override)
        rows = s4_rows(h, "512-25")
        for _ in range(30):
            p = packet(h["query"], [r["text"] for r in rng.sample(rows, 60)])
            assert read(p)["action"] == s4_read(p)["action"]


def rows_of(texts):
    return [Record(f"r{i:02d}", "a", "topic", "T", t, i, i) for i, t in enumerate(texts)]


def test_fast_pack_equals_slow_pack():
    rng = random.Random(11)
    words = "Día proyecto Jade serie lijar la mesa, pulir el suelo. 12 ab3 ¿qué?".split()
    for _ in range(200):
        rows = rows_of([" ".join(rng.choice(words) for _ in range(rng.randint(1, 12)))
                        for _ in range(rng.randint(1, 30))])
        order = list(range(len(rows)))
        rng.shuffle(order)
        budget = rng.randint(20, 900)
        assert fast_pack(rows, order, len, budget) == slow_pack(rows, order, len, budget)
        for r in rows:
            body = _json({"id": r.id, "text": r.text})[2:-2]
            assert len(PRETOKEN.findall(body + MID)) <= len(body + MID)
    assert fast_pack(rows_of(["x" * 50]), [0], len, 10) == []


def small():
    return [Record("i", "a", "identity", "", "Me gustan las respuestas cortas.", 1, 1),
            Record("s", "a", "current", "Delta", "Día 9, proyecto Delta. Fase de seguimiento.", 9, 9),
            Record("o", "a", "current", "Otro", "Día 8, proyecto Otro. Fase de beta.", 8, 8),
            Record("new", "a", "topic", "Delta", "alpha", 7, 7),
            Record("mid", "a", "topic", "Delta", "beta uno", 5, 5),
            Record("old", "a", "topic", "Delta", "beta dos", 3, 3),
            Record("w", "a", "work", "Delta", "alpha", 8, 8, ("old",))]


def fake(texts):
    return [[1.0, 0.0] if "beta" in t or t.startswith("¿") else [0.0, 1.0] for t in texts]


def test_hybrid_status_links_and_equalities(tmp_path):
    pytest.importorskip("numpy")
    db = tmp_path / "w.db"
    checkpoint(db, small(), "a", 10, save=True)
    opts = dict(account="a", cutoff=10, count=len, encode=fake)
    tight = dict(opts, count=lambda s: 3 * len(s))  # additive, as GPT-2 is at entry boundaries
    for query in ("¿Y ahora qué?", "¿Qué toca en Delta?", "Seguimos"):
        for o in (opts, tight):
            assert project_fast(small(), query=query, **o) == retrieve(
                small(), query=query, arm="R", database=db, **o) or resolve(
                raw_records(small(), "a", 10), query)
            assert hybrid(small(), query=query, database=db, **o) == hybrid(
                small(), query=query, database=db, quick=False, **o)
    # Resolved: the linked source enters first; without links H is P.
    p = project_fast(small(), query="¿Qué toca en Delta?", **tight)
    h, links = hybrid(small(), query="¿Qué toca en Delta?", database=db, **tight)
    assert links == [("w", "old")] and "old" in h.ids
    assert hybrid(small(), query="¿Qué toca en Delta?", database=db, links=False, **tight) == (p, [])
    # Unresolved: status records first, newest first, and no link.
    h, links = hybrid(small(), query="¿Y ahora qué?", database=db,
                      **dict(opts, count=lambda s: 5 * len(s)))
    r = project_fast(small(), query="¿Y ahora qué?", **dict(opts, count=lambda s: 5 * len(s)))
    assert links == [] and {"s", "o"} <= set(h.ids) and "w" not in h.ids
    assert len(h.ids) < 6 and not {"s", "o"} <= set(r.ids)
    with pytest.raises(ValueError, match="segment"):
        project_fast(small(), query="Delta", **dict(opts, count=lambda s: len(s) // 3))


def test_mcp_route_credits_line_ids_and_fits(tmp_path):
    case, h, label = history("switch", "direct", "plain")
    rows, raw = snapshot(case, h, "512-10")

    class Words:
        def rank(self, query, texts, cache=None):
            assert isinstance(cache, OrderedDict) and not cache
            words = _words(query)
            return sorted(range(len(texts)), key=lambda i: -len(words & _words(texts[i])))

    store = memory_store(rows, case, 100)
    try:
        assert len(store.all()) == len(raw)
        loose = mcp_route((store, Words()), query=h["query"], count=lambda s: len(s) // 4)
        assert "Lines ending in [...]" not in loose.rendered and len(loose.ids) == 20
        assert set(loose.ids) <= raw and loose.tokens == len(loose.rendered) // 4
        context = json.loads(loose.rendered.split("\n", 1)[1])["context"]
        assert context.startswith("INFINITO, the user's long-term memory")
        assert read(loose)["action"]
        # Just over the cap uncut: the hook's fit trims the longest lines, every ID stays.
        scale = 2100 / len(loose.rendered)
        cut = mcp_route((store, Words()), query=h["query"], count=lambda s: int(len(s) * scale))
        assert "Lines ending in [...]" in cut.rendered and cut.tokens <= 2000
        assert cut.ids == loose.ids
        with pytest.raises(ValueError, match="over-budget"):
            mcp_route((store, Words()), query=h["query"], count=lambda s: 4 * len(s))
    finally:
        store.close()
    assert FreshRanker(Words()).rank("a b", ["b", "c"]) == [0, 1]


def test_judge_flags_leaks_budget_tokens_and_provenance():
    case, h, label = history("switch", "direct", "cancel")
    work = next(r for r in h["core"] if r["layer"] == "work" and r["account"] == case
                and r["sources"] == [label["answer"]])
    good = dict(text="x" * 40, action=label["expected"], ids=label["required"], tokens=40,
                links=[[work["id"], label["answer"]]])
    assert judge(case, h, label, good, len)["ok"] == 1
    bad = [dict(good, text=good["text"] + label["prohibited"][0]),
           dict(good, text=good["text"] + label["blocked_ids"][0]),
           dict(good, tokens=41), dict(good, text="x" * 2001, tokens=2001),
           dict(good, links=[[label["support"][0], label["answer"]]]),
           dict(good, action="ACLARAR"), dict(good, ids=[label["answer"]]),
           {"error": "missing"}]
    for run in bad:
        assert judge(case, h, label, run, len)["ok"] == 0
    assert nearest([5, 1, 3], 0.95) == 5


@pytest.mark.skipif(not (os.environ.get("S1_MODEL_CACHE") and os.environ.get("S5_RANKER")),
                    reason="local models required")
def test_local_models_equalities_and_all_arms(tmp_path):
    pytest.importorskip("numpy")
    from observatory.adaptive_context_s1 import local_models
    from observatory.s4_arms import project_rag
    from observatory.s5_trial import ranker

    count, encode = local_models(os.environ["S1_MODEL_CACHE"])
    meaning = ranker(os.environ["S5_RANKER"])
    for stratum, link, override in (("switch", "direct", "cancel"), ("ambiguous", "stale", "plain"),
                                    ("resume", "direct", "reprioritize")):
        case, h, label = history(stratum, link, override, seed="models")
        for condition in ("512-25", "1024-25"):
            rows, _ = snapshot(case, h, condition)
            db = tmp_path / f"{stratum}-{condition}.db"
            checkpoint(db, rows, case, 100, save=True)
            opts = dict(account=case, cutoff=100, query=h["query"], count=count, encode=encode)
            assert project_fast(rows, **opts) == project_rag(rows, **opts)
            assert hybrid(rows, database=db, **opts) == hybrid(rows, database=db, quick=False,
                                                               **opts)
            for r in raw_records(rows, case, 100):
                body = _json({"id": r.id, "text": r.text})[2:-2]
                for tail in (MID, END):
                    assert len(PRETOKEN.findall(body + tail)) <= count(body + tail)
            store = memory_store(rows, case, 100)
            for arm in ARMS:
                p, _ = attempt(arm, rows, database=db, memory=(store, meaning), **opts)
                assert 0 < p.tokens == count(p.rendered) <= 2000
                assert read(p)["action"]
                assert not any(x in p.rendered for x in label["prohibited"])
                assert not set(label["blocked_ids"]) & set(p.ids)
            store.close()
