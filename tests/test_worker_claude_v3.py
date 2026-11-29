"""Claude adapter contract tests. No real Claude call or billing."""
import json
import os
import sys
from pathlib import Path

import pytest

from src.infinito3 import worker_client as w
from src.infinito3 import worker_claude as c


def test_command_fixed_and_no_tools():
    args = c.command("/opt/claude", .20)
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--disallowedTools") + 1] == "mcp__*"
    assert "--safe-mode" in args and "--restricted" in args
    assert "--dangerously-skip-permissions" not in args
    assert "--no-session-persistence" in args
    assert args[args.index("--max-budget-usd") + 1] == "0.2"


@pytest.mark.parametrize("budget", [0, -1, 6, float("nan"), float("inf"), True])
def test_explicit_bounded_budget(budget):
    with pytest.raises(ValueError):
        c.command("/opt/claude", budget)


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    source = root / "main.py"
    source.write_text("def f(): return 1\n", encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    base = w.StaticReview({"app": w.Project(root, ("main.py",))}, artifacts)
    job = {"id": "a" * 32, "fence": 1, "spec": {"capability": "code.review", "project": "app"}}
    return base, job, source, artifacts


def test_model_review_only_selected_files_one_shot(world):
    base, job, source, artifacts = world
    calls = []
    def run(binary, budget, payload, checkpoint):
        checkpoint()
        calls.append(json.loads(payload))
        return {"review": "Finding: document return value.", "estimated_cost_usd": .01}
    adapter = c.ClaudeReview(base, sys.executable, .1, runner=run)
    original = source.read_bytes()
    result = adapter.run(job, lambda: None)
    assert result[0] == "completed"
    assert calls[0]["files"][0]["source"] == original.decode()
    assert source.read_bytes() == original
    digest = result[1].split(":")[1]
    artifact = json.loads((artifacts / (digest + ".json")).read_bytes())
    assert artifact["review"].startswith("Finding")
    assert "source" not in artifact["files"][0]
    with pytest.raises(w.Refused):
        adapter.run(job, lambda: None)
    assert len(calls) == 1


def test_unapproved_project_and_capability_never_launch(world):
    base, job, _, _ = world
    def run(*args):
        pytest.fail("model must not run")
    adapter = c.ClaudeReview(base, sys.executable, .1, runner=run)
    with pytest.raises(w.Refused):
        adapter.run({**job, "spec": {"capability": "code.prepare", "project": "app"}}, lambda: None)
    with pytest.raises(w.Refused):
        adapter.run({**job, "spec": {"capability": "code.review", "project": "other"}}, lambda: None)


def test_ambiguous_model_failure_is_halt(world):
    base, job, _, _ = world
    def run(*args):
        raise OSError("provider result lost")
    adapter = c.ClaudeReview(base, sys.executable, .1, runner=run)
    with pytest.raises(w.Halt):
        adapter.run(job, lambda: None)


def test_real_invocation_contract_with_fake_process(monkeypatch, tmp_path):
    observed = {}
    class Process:
        returncode = 0
        pid = 1
        def poll(self):
            return 0
    def launch(argv, **kwargs):
        observed.update(kwargs)
        observed["argv"] = argv
        assert kwargs["stdin"].read() == b"test input"
        kwargs["stdout"].write(json.dumps({"type": "result", "subtype": "success",
                                           "is_error": False, "result": "review",
                                           "total_cost_usd": .02}).encode())
        kwargs["stdout"].flush()
        return Process()
    monkeypatch.setattr(c.subprocess, "Popen", launch)
    monkeypatch.setenv("INFINITO_WORKER_TOKEN", "never forwarded")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "never forwarded")
    assert c.invoke(sys.executable, .1, b"test input", lambda: None)["review"] == "review"
    assert observed["shell"] is False
    assert "INFINITO_WORKER_TOKEN" not in observed["env"]
    assert "ANTHROPIC_API_KEY" not in observed["env"]
    assert not Path(observed["cwd"]).exists()


def test_cli_requires_explicit_upload_and_one_shot():
    with pytest.raises(SystemExit):
        w.main(["config.json", "--claude-exe", sys.executable, "--budget-usd", "0.1", "--once"])
    with pytest.raises(SystemExit):
        w.main(["config.json", "--claude-exe", sys.executable, "--budget-usd", "0.1", "--allow-source-upload"])
