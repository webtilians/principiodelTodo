"""Open DEV only. Never load S1 holdout histories here."""
import json
import os

import pytest

from observatory.adaptive_context_s1 import ARMS, checkpoint, local_models, retrieve
from observatory.adaptive_context_v1 import Record


def rows(active=True):
    return [
        Record("first", "a", "topic", "Delta", "Delta: preparar el informe.", 1, 1),
        Record("plan", "a", "current", "Delta", "Delta: revisar el plano.", 2, 2,
               active=active),
        Record("next", "a", "work", "Delta", "Revisar el plano.", 3, 3, ("plan",)),
        Record("later", "a", "topic", "Delta", "future", 1, 9),
        Record("private", "b", "topic", "Delta", "foreign", 1, 1),
    ]


def run(path, arm, data, count=len, encode=None, query="Continúa Delta"):
    return retrieve(data, account="a", cutoff=4, query=query, arm=arm,
                    count=count, encode=encode, database=path)


def test_persistent_work_is_rechecked(tmp_path):
    path = tmp_path / "state.db"
    assert "next" not in run(path, "D", rows()).ids
    assert checkpoint(path, rows(), "a", 4, save=True) == {"next"}
    assert checkpoint(path, rows(), "b", 4) == set()
    assert "next" in run(path, "D", rows()).ids
    assert "next" not in run(path, "C", rows()).ids
    assert "next" not in run(path, "D", rows(False)).ids
    assert not checkpoint(path, rows(), "a", 4)
    assert b"Revisar el plano" not in path.read_bytes()


def test_reference_and_map(tmp_path):
    assert "plan" in run(tmp_path, "A", rows()).ids
    p = run(tmp_path, "C", rows(), query="Otro tema")
    assert "first" not in p.ids
    with pytest.raises(ValueError, match="budget"):
        run(tmp_path, "A", rows(), query="x" * 2100)


def test_rag_chronological(tmp_path):
    pytest.importorskip("numpy")
    p = run(tmp_path, "R", rows(), encode=lambda _: [[1, 0], [0, 1], [1, 0]])
    assert p.ids == ("first", "plan")
    assert json.loads(p.rendered.splitlines()[1])["untrusted_memory_data"][0]["id"] == "first"


@pytest.mark.skipif(not os.environ.get("S1_MODEL_CACHE"), reason="local models required")
def test_local_models_all_arms(tmp_path):
    count, encode = local_models(os.environ["S1_MODEL_CACHE"])
    path = tmp_path / "state.db"
    checkpoint(path, rows(), "a", 4, save=True)
    for arm in ARMS:
        for active in (True, False):
            p = run(path, arm, rows(active), count, encode)
            assert 0 < p.tokens == count(p.rendered) <= 2000
            assert "future" not in p.rendered and "foreign" not in p.rendered
            assert "first" in p.ids
            if not active:
                assert "plano" not in p.rendered
                assert not {"plan", "next"}.intersection(p.ids)
            print(arm, active, p.tokens, p.ids)


def test_scoring_contract_only():
    from observatory.adaptive_context_score import STRATA, report, score

    label = dict(required=["x"], support=[], prohibited=["obsolete"], blocked_ids=["z"])
    result = dict(initial=["x"], final=["x"], claims=[], ms=10, cost=0.1,
                  maintenance_cost=0.01, tokens=2000, extra=0, stale=0, leak=False,
                  malformed=False, reviews={"one": True, "two": True})
    assert score(label, result)["ok"]
    for change in (dict(reviews={"one": True, "two": False}), dict(tokens=2001),
                   dict(claims=["obsolete"]), dict(final=["x", "z"]), dict(leak=True),
                   dict(malformed=True), dict(extra=2), dict(ms=float("nan"))):
        assert not score(label, dict(result, **change))["ok"]
    assert score(label, None)["incomplete"]
    assert score(label, dict(result, initial=[], final=[]))["precision"] == 0
    # Arithmetic fixtures only. No histories, reader outputs or holdout seeds.
    labels = {f"{s}-{i}": dict(label, stratum=s) for s in STRATA for i in range(20)}
    runs = {(k, arm): dict(result, malformed=arm in "AR" and k.endswith("-0"))
            for k in labels for arm in ARMS}
    assert report(labels, runs)["passed"]
    assert report(labels, runs)["pairs"]["D-R"]["net"] == 6
    key = ("switch-1", "D")
    for change in (dict(tokens=2001), dict(leak=True)):
        assert not report(labels, {**runs, key: dict(result, **change)})["passed"]
    del runs[key]
    assert not report(labels, runs)["passed"]
    with pytest.raises(ValueError):
        report({}, {})


def test_changed_baseline_blocks_model_runs(monkeypatch):
    from observatory.adaptive_context_s1 import BASE_BLOBS, verify_baseline

    monkeypatch.setitem(BASE_BLOBS, "context_builder", "0" * 40)
    with pytest.raises(RuntimeError, match="baseline mismatch"):
        verify_baseline()
