import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from observatory import muse_associations as screen
from observatory.muse_gate import compare


def test_archived_decision_and_mismatch():
    path = Path(__file__).resolve().parents[1] / "docs" / "MUSE_INITIAL_2026-12-20.json"
    runs = json.loads(path.read_text(encoding="utf-8"))
    left, right = runs["qwen.all.log"], runs["muse.all.log"]
    assert compare(left, right) == {"decision": "stop", "reason": "incomplete repetitions"}
    right[1]["mode"] = "muse-final"
    with pytest.raises(ValueError, match="Different protocols"):
        compare(left, right)


@pytest.mark.parametrize("suffix", ["assistant", "other"])
def test_final_requires_muse_template(monkeypatch, capsys, suffix):
    def respond(port, path, body=None):
        if path == "/v1/models":
            return {"data": [{"id": "muse"}]}
        if path == "/apply-template":
            return {"prompt": "<|start|>" + suffix}
        assert path == "/completion"
        assert body["prompt"].endswith("assistant to=user<|message|>")
        assert body["n_predict"] == 128
        return dict(content='{"links":[]}', tokens_predicted=5, tokens_evaluated=512, stop_type="eos")

    monkeypatch.setattr(screen, "api", respond)
    code = screen.run(SimpleNamespace(api="muse-final", context=4096, model="muse",
                                     port=1, digest="mock", runtime="mock"))
    lines = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert code == int(suffix != "assistant")
    assert lines[-1]["failures"] == (0 if suffix == "assistant" else 3)
