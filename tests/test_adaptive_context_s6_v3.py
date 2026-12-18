"""S6: write-time packer cache. W is S5's hybrid with cached embeddings and counts."""
import hashlib
import os

import pytest

from observatory.adaptive_context_s1 import checkpoint
from observatory.adaptive_context_v1 import Record
from observatory.s5_arms import END, MID, hybrid, raw_records
from observatory.s5_histories import generate
from observatory.s5_trial import ORDER as S5_ORDER
from observatory.s5_trial import WARMUP as S5_WARMUP
from observatory.s5_trial import snapshot
from observatory.s6_audit import WRITE_LIMIT, write_costs
from observatory.s6_cache import cached_hybrid, entry_body, read_cache, write_cache
from observatory.s6_trial import ARMS, ORDER, WARMUP, w_differs


def test_schedule_matches_protocol():
    assert ARMS == "AMRPDLHW" and ORDER == 6181218 != S5_ORDER
    assert WARMUP == "public-warmup-S6" != S5_WARMUP and WRITE_LIMIT == 10.0


def small():
    return [Record("i", "a", "identity", "", "Me gustan las respuestas cortas.", 1, 1),
            Record("s", "a", "current", "Delta", "Día 9, proyecto Delta. Fase de seguimiento.", 9, 9),
            Record("o", "a", "current", "Otro", "Día 8, proyecto Otro. Fase de beta.", 8, 8),
            Record("new", "a", "topic", "Delta", "alpha", 7, 7),
            Record("mid", "a", "topic", "Delta", "beta uno", 5, 5),
            Record("old", "a", "topic", "Delta", "beta dos", 3, 3),
            Record("w", "a", "work", "Delta", "alpha", 8, 8, ("old",))]


def encoder(calls=None):
    """Deterministic float32 vectors, one per text, independent of the batch."""
    import numpy as np

    def encode(texts):
        if calls is not None:
            calls.append(list(texts))
        return np.asarray([np.frombuffer(hashlib.sha256(t.encode()).digest()[:16],
                                         dtype=np.uint8) for t in texts], dtype=np.float32)
    return encode


def counter(scale, calls=None):
    def count(text):
        if calls is not None:
            calls.append(text)
        return scale * len(text)
    return count


def test_w_equals_h_and_calls_models_only_for_the_query(tmp_path):
    np = pytest.importorskip("numpy")
    db = tmp_path / "w.db"
    checkpoint(db, small(), "a", 10, save=True)
    raw = raw_records(small(), "a", 10)
    costs, commit_ms, stored = write_cache(db, small(), "a", 10, count=counter(3),
                                           encode=encoder())
    assert len(costs) == len(raw) and commit_ms >= 0 and stored == [16 * 4 + 16] * len(raw)
    vectors, sizes = read_cache(db, "a")
    assert set(vectors) == {r.text for r in raw} and len(sizes) == 2 * len(raw)
    for r in raw:
        assert vectors[r.text].dtype == np.float32
        assert sizes[entry_body(r) + MID] == 3 * len(entry_body(r) + MID)
    bodies = {entry_body(r) + tail for r in raw for tail in (MID, END)}
    for scale in (1, 3, 5):
        scaled = tmp_path / f"w{scale}.db"
        checkpoint(scaled, small(), "a", 10, save=True)
        write_cache(scaled, small(), "a", 10, count=counter(scale), encode=encoder())
        for query in ("¿Y ahora qué?", "¿Qué toca en Delta?", "Seguimos", "beta"):
            encoded, counted = [], []
            packet, links, split = cached_hybrid(
                small(), account="a", cutoff=10, query=query, database=scaled,
                count=counter(scale, counted), encode=encoder(encoded))
            assert (packet, links) == hybrid(small(), account="a", cutoff=10, query=query,
                                             database=scaled, count=counter(scale),
                                             encode=encoder())
            assert encoded == [[query]] and not bodies & set(counted)
            assert set(split) == {"read_ms", "model_ms", "rest_ms"}
            assert min(split.values()) >= 0
    _, links, _ = cached_hybrid(small(), account="a", cutoff=10, query="¿Qué toca en Delta?",
                                database=db, count=counter(3), encode=encoder())
    assert links == [("w", "old")]


def test_cache_miss_and_invalid_embedding_are_errors(tmp_path):
    np = pytest.importorskip("numpy")
    db = tmp_path / "w.db"
    checkpoint(db, small(), "a", 10, save=True)
    write_cache(db, small(), "a", 10, count=counter(1), encode=encoder())
    later = small() + [Record("x", "a", "topic", "Delta", "nueva nota", 9, 9)]
    with pytest.raises(ValueError, match="cache miss"):
        cached_hybrid(later, account="a", cutoff=10, query="Delta", database=db,
                      count=counter(1), encode=encoder())
    for wrong in (lambda texts: [[1.0, 0.0] for _ in texts],
                  lambda texts: np.ones((len(texts), 2), dtype=np.float64),
                  lambda texts: np.full((len(texts), 2), np.nan, dtype=np.float32)):
        with pytest.raises(ValueError, match="invalid embedding"):
            write_cache(tmp_path / f"{id(wrong)}.db", small(), "a", 10, count=counter(1),
                        encode=wrong)


@pytest.mark.parametrize("stratum,link,override,multi", [
    ("switch", "direct", "cancel", False), ("ambiguous", "stale", "plain", False),
    ("resume", "direct", "reprioritize", True), ("distractors", "missing", "plain", False)])
def test_w_equals_h_on_generated_snapshots(tmp_path, stratum, link, override, multi):
    pytest.importorskip("numpy")
    case, h, _ = generate(f"unit-s6-{stratum}-{link}", stratum, link, override, multi=multi)
    for condition in ("512-10", "512-50"):
        rows, _ = snapshot(case, h, condition)
        db = tmp_path / f"{condition}.db"
        checkpoint(db, rows, case, h["cutoff"], save=True)
        write_cache(db, rows, case, h["cutoff"], count=counter(1), encode=encoder())
        opts = dict(account=case, cutoff=h["cutoff"], query=h["query"], database=db,
                    count=len, encode=encoder())
        packet, links, _ = cached_hybrid(rows, **opts)
        assert (packet, links) == hybrid(rows, **opts)
        assert 0 < packet.tokens <= 2000


def test_w_differs_flags_any_difference_or_failure():
    base = dict(text="t", ids=["a"], tokens=5, links=[])
    runs = {("k", "512-10", "H"): base, ("k", "512-10", "W"): dict(base, ms=1),
            ("k", "512-25", "H"): base, ("k", "512-25", "W"): dict(base, tokens=6),
            ("k", "512-50", "H"): base,
            ("k", "1024-25", "H"): dict(base, error="x"), ("k", "1024-25", "W"): base}
    keys = [("k", c) for c in ("512-10", "512-25", "512-50", "1024-25")]
    assert w_differs(runs, keys) == keys[1:]


def test_write_costs_by_condition():
    writes = {("k", "512-10"): dict(records=2, per_record=[1.0, 3.0], commit_ms=4.0,
                                    cache_ms=8.0, bytes=2064),
              ("j", "512-10"): dict(records=2, per_record=[2.0, 12.0], commit_ms=2.0,
                                    cache_ms=16.0, bytes=2064)}
    found = write_costs(writes)["512-10"]
    assert found["records"] == 4 and found["p50"] == 2.0 and found["p95"] == 12.0
    assert found["max"] == 12.0 and found["bytes_per_memory"] == 1032
    assert found["commit_p95"] == 4.0 and write_costs(writes)["1024-25"]["records"] == 0


@pytest.mark.skipif(not os.environ.get("S1_MODEL_CACHE"), reason="local models required")
def test_local_models_cache_is_exact_and_w_equals_h(tmp_path):
    np = pytest.importorskip("numpy")
    from observatory.adaptive_context_s1 import local_models

    count, encode = local_models(os.environ["S1_MODEL_CACHE"])
    for stratum, link, override in (("switch", "direct", "cancel"),
                                    ("ambiguous", "stale", "plain")):
        case, h, _ = generate(f"models-s6-{stratum}", stratum, link, override)
        for condition in ("512-25", "1024-25"):
            rows, _ = snapshot(case, h, condition)
            raw = raw_records(rows, case, h["cutoff"])
            db = tmp_path / f"{stratum}-{condition}.db"
            checkpoint(db, rows, case, h["cutoff"], save=True)
            costs, _, _ = write_cache(db, rows, case, h["cutoff"], count=count, encode=encode)
            assert len(costs) == len(raw) == int(condition.split("-")[0])
            vectors, sizes = read_cache(db, case)
            batch = np.asarray(encode([h["query"]] + [r.text for r in raw]))
            for k, r in enumerate(raw, 1):
                assert vectors[r.text].tobytes() == batch[k].tobytes()
                assert sizes[entry_body(r) + END] == count(entry_body(r) + END)
            opts = dict(account=case, cutoff=h["cutoff"], query=h["query"], database=db,
                        count=count, encode=encode)
            packet, links, _ = cached_hybrid(rows, **opts)
            assert (packet, links) == hybrid(rows, **opts)
            assert packet.tokens == count(packet.rendered) <= 2000
