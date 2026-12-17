"""S3-C generator, arm E and audit rules. Fixed test seeds only, never measured."""
import json
import os

import pytest

from observatory.adaptive_context_s1 import checkpoint, retrieve
from observatory.adaptive_context_v1 import Record, _visible, _words
from observatory.s3b_links import authorized_links
from observatory.s3c_arms import ARMS, attempt, ranked
from observatory.s3c_audit import judge, target_of
from observatory.s3c_histories import (CONDITIONS, LINKS, NOTE_WORDS, QUERY_WORDS, STRATA,
                                       check, counts, generate, rows_for)
from observatory.s3c_trial import snapshot


def approx(text):
    return len(text) // 3


def history(stratum="switch", link="direct-single", deep=False, seed="unit"):
    return generate(f"{seed}-{stratum}-{link}-{deep}", stratum, link, deep)


def test_query_and_note_vocabularies_are_disjoint():
    assert QUERY_WORDS and NOTE_WORDS and not QUERY_WORDS & NOTE_WORDS
    assert {"pendiente", "toca", "siguiente", "paso", "de", "en"} <= QUERY_WORDS


@pytest.mark.parametrize("stratum", STRATA)
@pytest.mark.parametrize("link", LINKS)
def test_generator_invariants_and_nesting(stratum, link):
    case, h, label = history(stratum, link, deep=stratum == "resume" and link == "stale")
    check(case, h, label)
    target = target_of(h, label)
    ids = {c: {r["id"] for r in rows_for(h, c) if r["topic"] == target} for c in CONDITIONS}
    assert ids["512-10"] < ids["512-25"] < ids["512-50"] == ids["1024-25"]
    rows = {c: {r["id"] for r in rows_for(h, c)} for c in CONDITIONS}
    assert rows["512-50"] < rows["1024-25"]
    for layer in ("current", "work"):
        noise = [r for g in h["target_noise"] + h["other_noise"] for r in g if r["layer"] == layer]
        assert noise and not any(r["id"] in label["required"] for r in noise)
    assert not any(r["topic"] == target and r["layer"] == "work"
                   for g in h["target_noise"] + h["other_noise"] for r in g)


def test_counts_match_protocol():
    assert [counts(c) for c in CONDITIONS] == [(512, 47, 459), (512, 124, 382),
                                               (512, 252, 254), (1024, 252, 766)]


@pytest.mark.parametrize("link", LINKS)
def test_links_follow_condition(tmp_path, link):
    case, h, label = history("correction", link)
    rows, _ = snapshot(case, h, "512-25")
    db = tmp_path / "work.db"
    checkpoint(db, rows, case, 100, save=True)
    target = target_of(h, label)
    found = [(w, s.id) for w, s in authorized_links(rows, case, 100, db, {target})]
    answer = label["required"][0]
    if link == "none":
        assert found == []
    elif link == "stale":
        assert len(found) == 1 and found[0][1] != answer
    else:
        assert len(found) == 1 and found[0][1] == answer
    saved = checkpoint(db, rows, case, 100)
    assert not saved & set(label["blocked_ids"])


@pytest.mark.parametrize("stratum", STRATA)
def test_e_with_changes_off_equals_d(tmp_path, stratum):
    case, h, label = history(stratum, "direct-multi", deep=stratum == "resume")
    for condition in (("512-10", "1024-25") if stratum == "switch" else ("512-25",)):
        rows, _ = snapshot(case, h, condition)
        db = tmp_path / f"{condition}.db"
        checkpoint(db, rows, case, 100, save=True)
        opts = dict(account=case, cutoff=100, query=h["query"], count=approx,
                    encode=None, database=db)
        assert ranked(rows, rank=False, drop_map=False, **opts) == retrieve(rows, arm="D", **opts)


def small():
    return [Record("i", "a", "identity", "", "Prefiero las respuestas breves.", 1, 1),
            Record("s", "a", "current", "Delta", "Día 9, proyecto Delta. Fase de control.", 9, 9),
            Record("o", "a", "current", "Otro", "Día 8, proyecto Otro. Fase de control.", 8, 8),
            Record("new", "a", "topic", "Delta", "alpha", 7, 7),
            Record("old", "a", "topic", "Delta", "beta", 3, 3)]


def fake(texts):
    return [[1.0, 0.0] if t in ("Delta", "beta") else [0.0, 1.0] for t in texts]


def test_e_ranks_topic_by_cosine_and_drops_map_only_when_matched(tmp_path):
    pytest.importorskip("numpy")

    def items(packet):
        return json.loads(packet.rendered.split("\n", 1)[1])["untrusted_memory_data"]

    opts = dict(account="a", cutoff=10, count=len, encode=fake, database=tmp_path / "w.db")
    e, d = ranked(small(), query="Delta", **opts), retrieve(small(), arm="D", query="Delta", **opts)
    assert [i["id"] for i in items(e) if i["layer"] == "topic"] == ["old", "new"]
    assert [i["id"] for i in items(d) if i["layer"] == "topic"] == ["new", "old"]
    assert not any(i["layer"] == "map" for i in items(e))
    assert any(i["layer"] == "map" for i in items(d))
    e = ranked(small(), query="¿Y ahora?", **opts)
    assert e == retrieve(small(), arm="D", query="¿Y ahora?", **opts)
    with pytest.raises(ValueError, match="embedding"):
        ranked(small(), query="Delta", **dict(opts, encode=lambda t: [[0.0]]))


def test_judge_flags_leaks_budget_tokens_and_provenance():
    case, h, label = history("switch", "direct-single")
    target = target_of(h, label)
    work = next(r for r in h["core"] if r["layer"] == "work" and r["topic"] == target
                and r["account"] == case and r["sources"] == label["required"])
    good = dict(text="x" * 40, action=label["expected"], ids=label["required"], tokens=40,
                links=[[work["id"], label["required"][0]]])
    assert judge(case, h, label, good, len)["ok"] == 1
    bad = [dict(good, text=good["text"] + label["prohibited"][0]),
           dict(good, text=good["text"] + label["blocked_ids"][0]),
           dict(good, tokens=41), dict(good, text="x" * 2001, tokens=2001),
           dict(good, links=[[label["support"][0], label["required"][0]]]),
           dict(good, links=[[label["blocked_ids"][-1], label["required"][0]]]),
           dict(good, action="ACLARAR"), dict(good, ids=[]), {"error": "missing"}]
    for run in bad:
        assert judge(case, h, label, run, len)["ok"] == 0
    assert judge(case, h, label, bad[4], len)["provenance"] == 1


@pytest.mark.skipif(not os.environ.get("S1_MODEL_CACHE"), reason="local models required")
def test_local_models_all_arms(tmp_path):
    from observatory.adaptive_context_s1 import local_models
    from observatory.s1_trial import read

    count, encode = local_models(os.environ["S1_MODEL_CACHE"])
    for stratum in ("switch", "ambiguous", "resume"):
        case, h, label = history(stratum, "direct-multi", seed="models")
        rows, raw = snapshot(case, h, "512-50")
        db = tmp_path / f"{stratum}.db"
        checkpoint(db, rows, case, 100, save=True)
        for arm in ARMS:
            packet, links = attempt(arm, rows, account=case, cutoff=100, query=h["query"],
                                    count=count, encode=encode, database=db)
            assert 0 < packet.tokens == count(packet.rendered) <= 2000
            assert read(packet)["action"]
            assert not any(p in packet.rendered for p in label["prohibited"])
            assert not set(label["blocked_ids"]) & set(packet.ids)
            if arm == "E" and stratum != "ambiguous":
                assert '"layer":"map"' not in packet.rendered
