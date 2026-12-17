"""S4 generator, reader, arms P and fast L, and audit rules. Fixed test seeds only."""
import json
import os
import random
from collections import Counter

import pytest

from observatory.adaptive_context_s1 import checkpoint, retrieve
from observatory.adaptive_context_v1 import Packet, Record
from observatory.s1_trial import read as s1_read
from observatory.s3b_links import authorized_links, linked
from observatory.s3c_histories import generate as s3c_generate
from observatory.s3c_histories import rows_for as s3c_rows
from observatory.s4_arms import ARMS, attempt, fused, linked_fast, project_rag
from observatory.s4_audit import judge, nearest, target_of
from observatory.s4_histories import (CONDITIONS, LEVELS, LINKS, NAMES, OTHER_VERBS, OVERRIDES,
                                      QUERY_WORDS, SHARED_VERBS, STRATA, TEMPLATE_WORDS, check,
                                      counts, design, dev_design, generate, rows_for)
from observatory.s4_reader import CANCEL, PRIORITY, decide, read
from observatory.s4_trial import snapshot


def history(stratum="switch", link="direct", override="plain", deep=False, multi=False,
            seed="unit"):
    return generate(f"{seed}-{stratum}-{link}-{override}-{deep}-{multi}", stratum, link,
                    override, deep, multi)


def packet(query, texts):
    body = json.dumps({"untrusted_memory_data": [{"text": t} for t in texts]}, ensure_ascii=False)
    return Packet(json.dumps({"query": query}) + "\n" + body, 0, ())


def test_vocabulary_shares_verbs_but_never_project_names():
    from observatory.adaptive_context_v1 import _words

    assert len(SHARED_VERBS) == len(OTHER_VERBS) == 4
    assert all(_words(v) & QUERY_WORDS for v in SHARED_VERBS)
    assert not any(_words(v) & QUERY_WORDS for v in OTHER_VERBS)
    assert not {n.casefold() for n in NAMES} & TEMPLATE_WORDS
    assert any(_words(v) & QUERY_WORDS for v in CANCEL) and any(
        _words(v) & QUERY_WORDS for v in PRIORITY)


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
            direct = [s for s in block if s["link"] == "direct"]
            assert sum(s["multi"] for s in direct) == len(direct) // 2
            assert not any(s["multi"] for s in block if s["link"] != "direct")
    assert design() == plan


def test_dev_design_covers_every_link_and_override():
    plan = dev_design()
    assert len(plan) == 18 and len({(s["level"], s["stratum"]) for s in plan}) == 18
    seen = {(s["link"], s["override"]) for s in plan if s["stratum"] != "ambiguous"}
    assert seen == {(link, o) for link in LINKS for o in OVERRIDES}
    assert any(s["deep"] for s in plan) and any(s["multi"] for s in plan)


def test_counts_match_protocol():
    assert [counts(c, 4) for c in CONDITIONS] == [(512, 47, 459), (512, 124, 382),
                                                  (512, 252, 254), (1024, 252, 766)]
    assert [counts(c, 6) for c in CONDITIONS] == [(512, 45, 459), (512, 122, 382),
                                                  (512, 250, 254), (1024, 250, 766)]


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
    rows = {c: {r["id"] for r in rows_for(h, c)} for c in CONDITIONS}
    assert rows["512-50"] < rows["1024-25"]
    noise = [r for g in h["target_noise"] + h["other_noise"] for r in g]
    for layer in ("current", "work"):
        assert any(r["layer"] == layer for r in noise)
    assert not any(r["id"] in label["required"] for r in noise)
    assert not any(r["topic"] == target and r["layer"] == "work" for r in noise)
    for verbs in (CANCEL, PRIORITY):
        assert any(f". {v}: " in r["text"] for r in noise if r["topic"] == target for v in verbs)
    assert h["target_core"] == (6 if override != "plain" else 4)
    assert len(label["required"]) == (1 + (override != "plain") if stratum != "ambiguous" else 2)


def test_reader_overrides():
    q = "¿Qué toca hacer en Tilo?"
    a = "Día 60, proyecto Tilo. Toca: firmar el contrato, serie aa."
    b = "Día 63, proyecto Tilo. Encargo: pintar la valla, serie bb."
    assert read(packet(q, [a, b]))["action"] == "pintar la valla, serie bb"
    cancel = "Día 65, proyecto Tilo. Ya no toca: pintar la valla, serie bb."
    assert read(packet(q, [a, b, cancel]))["action"] == "firmar el contrato, serie aa"
    early = "Día 62, proyecto Tilo. Cancelada: pintar la valla, serie bb."
    assert read(packet(q, [a, b, early]))["action"] == "pintar la valla, serie bb"
    first = "Día 65, proyecto Tilo. Antes que nada: serie aa."
    assert read(packet(q, [a, b, first]))["action"] == "firmar el contrato, serie aa"
    assert read(packet(q, [b, first]))["action"] == "pintar la valla, serie bb"
    assert read(packet(q, [first, cancel]))["action"] == "ACLARAR"
    other = "Día 70, proyecto Vega. Toca: subir las fotos, serie cc."
    assert read(packet("¿Y ahora qué?", [a, other]))["action"] == "subir las fotos, serie cc"
    tie = "Día 70, proyecto Tilo. Etapa de control."
    assert read(packet("¿Y ahora qué?", [a, other, tie]))["action"] == "ACLARAR"
    assert decide("x", []) == "ACLARAR"


def test_reader_equals_s1_without_override_verbs():
    rng = random.Random(5)
    for stratum in ("switch", "ambiguous", "resume", "distractors"):
        case, h, label = s3c_generate(f"parity-{stratum}", stratum, "direct-multi")
        rows = s3c_rows(h, "512-25")
        for _ in range(40):
            texts = [r["text"] for r in rng.sample(rows, 60)]
            p = packet(h["query"], texts)
            assert read(p)["action"] == s1_read(p)["action"]


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("override", OVERRIDES)
def test_links_follow_condition(tmp_path, link, override):
    case, h, label = history("correction", link, override)
    rows, _ = snapshot(case, h, "512-25")
    db = tmp_path / "work.db"
    checkpoint(db, rows, case, 100, save=True)
    found = [(w, s.id) for w, s in authorized_links(rows, case, 100, db, {target_of(h, label)})]
    if link == "missing":
        assert found == []
    elif link == "stale":
        assert len(found) == 1 and found[0][1] != label["answer"]
    else:
        assert len(found) == 1 and found[0][1] == label["answer"]
    assert not checkpoint(db, rows, case, 100) & set(label["blocked_ids"])


def fake(texts):
    return [[1.0, 0.0] if "beta" in t or t.startswith("¿") else [0.0, 1.0] for t in texts]


def small():
    return [Record("i", "a", "identity", "", "Prefiero las respuestas breves.", 1, 1),
            Record("s", "a", "current", "Delta", "Día 9, proyecto Delta. Etapa de control.", 9, 9),
            Record("o", "a", "current", "Otro", "Día 8, proyecto Otro. Etapa de beta.", 8, 8),
            Record("new", "a", "topic", "Delta", "alpha", 7, 7),
            Record("mid", "a", "topic", "Delta", "beta uno", 5, 5),
            Record("old", "a", "topic", "Delta", "beta dos", 3, 3),
            Record("w", "a", "work", "Delta", "alpha", 8, 8, ("new",))]


def test_fused_order_ranks_matched_records_by_cosine_and_recency():
    rows = [r for r in small() if r.layer != "work"]
    scores = [1.0 if "beta" in r.text else 0.0 for r in rows]
    order = [rows[i].id for i in fused(rows, scores, "¿Qué toca en Delta?")]
    # cosine ranks: mid 1, old 2, new 3, s 4; recency: s 1, new 2, mid 3, old 4.
    assert order[:4] == ["mid", "s", "new", "old"]
    assert order[4:] == ["o", "i"]
    assert [rows[i].id for i in fused(rows, scores, "Seguimos")][:4] == order[:4]
    unmatched = [rows[i].id for i in fused(rows, scores, "¿Y ahora qué?")]
    assert unmatched == [r.id for r in sorted(rows, key=lambda r: (-scores[rows.index(r)], r.id))]


def test_p_equals_r_without_match_and_differs_with_one(tmp_path):
    pytest.importorskip("numpy")
    opts = dict(account="a", cutoff=10, count=len, encode=fake)
    for query in ("¿Y ahora qué?", "¿Qué toca hoy?"):
        assert project_rag(small(), query=query, **opts) == retrieve(
            small(), query=query, arm="R", database=tmp_path / "x.db", **opts)
    tight = dict(opts, count=lambda s: len(s) // 3)
    p = project_rag(small(), query="Delta", **tight)
    r = retrieve(small(), query="Delta", arm="R", database=tmp_path / "x.db", **tight)
    assert p.tokens <= 2000 and "w" not in p.ids
    with pytest.raises(ValueError, match="embedding"):
        project_rag(small(), query="Delta", **dict(opts, encode=lambda t: [[0.0]]))
    assert set(p.ids) <= {r.id for r in small()} and isinstance(r, Packet)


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
           dict(good, links=[[label["blocked_ids"][-1], label["answer"]]]),
           dict(good, action="ACLARAR"), dict(good, ids=[label["answer"]]),
           {"error": "missing"}]
    for run in bad:
        assert judge(case, h, label, run, len)["ok"] == 0
    assert judge(case, h, label, bad[4], len)["provenance"] == 1
    assert nearest([5, 1, 3], 0.95) == 5 and nearest(list(range(1, 21)), 0.95) == 19


@pytest.mark.skipif(not os.environ.get("S1_MODEL_CACHE"), reason="local models required")
def test_local_models_fast_equals_slow_and_all_arms_run(tmp_path):
    from observatory.adaptive_context_s1 import local_models

    count, encode = local_models(os.environ["S1_MODEL_CACHE"])
    for stratum, link, override in (("switch", "direct", "cancel"), ("ambiguous", "stale", "plain"),
                                    ("resume", "direct", "reprioritize"),
                                    ("distractors", "stale", "cancel")):
        case, h, label = history(stratum, link, override, seed="models")
        for condition in ("512-25", "1024-25"):
            rows, _ = snapshot(case, h, condition)
            db = tmp_path / f"{stratum}-{condition}.db"
            checkpoint(db, rows, case, 100, save=True)
            opts = dict(account=case, cutoff=100, query=h["query"], count=count,
                        encode=encode, database=db)
            assert attempt("D", rows, **opts) == (retrieve(rows, arm="D", **opts), [])
            assert linked_fast(rows, **opts) == linked(rows, **opts)
            for arm in ARMS:
                p, links = attempt(arm, rows, **opts)
                assert 0 < p.tokens == count(p.rendered) <= 2000
                assert read(p)["action"]
                assert not any(x in p.rendered for x in label["prohibited"])
                assert not set(label["blocked_ids"]) & set(p.ids)
            if stratum == "ambiguous":
                assert project_rag(rows, **opts) == retrieve(rows, arm="R", **opts)
