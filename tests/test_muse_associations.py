import json
from argparse import Namespace

import pytest

from observatory import muse_associations as screen


@pytest.mark.parametrize("seed", screen.SEEDS)
def test_panel(seed):
    prompt, gold = screen.panel(seed)
    assert len(gold) == 6 and len(prompt.splitlines()) == 13
    assert screen.score(json.dumps({"links": sorted(gold)}), gold) == dict(
        tp=6, fp=0, tn=6, fn=0, precision=1, recall=1)
    assert screen.score('{"links":[]}', gold)["precision"] is None
    assert screen.score('{"links":[1,2,3,4,5,6,7,8,9,10,11,12]}', gold)["precision"] == .5


@pytest.mark.parametrize("value", [[1, 1], [True], [0], [13], [1.0], ["2"], None, {}])
def test_bad_references(value):
    with pytest.raises(ValueError):
        screen.score(json.dumps({"links": value}), {1})


@pytest.mark.parametrize("api", ["ollama", "llama"])
def test_failed_calls_count(monkeypatch, capsys, api):
    def respond(port, path, body=None):
        if path == "/api/tags":
            return {"models": [{"name": "local", "digest": "test"}]}
        if path == "/api/version":
            return {"version": "test"}
        if path == "/v1/models":
            return {"data": [{"id": "local"}]}
        if body.get("seed", body.get("options", {}).get("seed")) == 404:
            raise TimeoutError("timeout")
        if api == "llama":
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}
        return {"message": {"content": "{}"}, "done": False}

    monkeypatch.setattr(screen, "api", respond)
    assert screen.run(Namespace(port=1, model="local", context=4096, api=api, digest="test", runtime="test")) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[-1]["failures"] == 3
    assert [r["failed"] for r in lines[1:-1]] == ["timeout", "incomplete", "incomplete"]
