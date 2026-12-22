import json
from types import SimpleNamespace as NS

import pytest

from scripts.bemula100_r2c_scope import run, score
from scripts.bemula100_r2c_run import dev


def test_source_metrics():
    rows = [("a", True, ""), ("b", False, ""), ("c", True, "")]
    assert score(rows, {"1": [(0, 1)], "2": [(0, 1)]}) == (["0"], ["1"])


def test_no_linked_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for split in ("lite", "full"):
        path = tmp_path / "bemula" / "data" / split
        path.mkdir(parents=True)
        record = dict(instance_id="sample:inst0",
                      forget_requests=[dict(request_text="forget X", target_fact_ids=["X"])],
                      sessions=[dict(turns=[dict(speaker="user", text="Y", linked_fact_ids=["Y"]),
                                            dict(speaker="user", text="forget X")])])
        (path / "dialogues.jsonl").write_text(json.dumps(record) if split == "full" else "")
    with pytest.raises(ValueError):
        dev(0)
    assert dev(0, allow_empty=True)[1] == [("Y", False, "")]


def test_batch_and_policy_isolation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    rows = [(f"Sentence {i}.", i == 0, "") for i in range(41)]
    monkeypatch.setattr("scripts.bemula100_r2c_scope.dev", lambda *a, **kw: ("forget", rows, "test"))
    calls = []

    def create(**kw):
        system, user = kw["messages"]
        query, batch = json.loads(user["content"])
        assert query == "forget" and all(len(pair) == 2 for row in batch for pair in row)
        calls.append((system["content"], len(batch)))
        return NS(choices=[NS(message=NS(content='{"ids":[]}'))])

    run(NS(create=create), 0)
    assert len(calls) == 50
    for policy in {p for p, _ in calls}:
        assert calls.count((policy, 40)) == 5
        assert calls.count((policy, 20)) == 10
    history = json.loads((tmp_path / "out/scope.json").read_text())
    assert len(history) == 4
    assert all(len(trials) == 5 and trials[0]["miss"] == ["0"] for trials in history.values())
