"""W5c tests: real Git base, fake model, no calls or source execution."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from src.infinito3 import worker_client as w, worker_prepare as p
from src.infinito3.worker_orchestrator import Orchestrator, Refused as ServerRefused

WORKER = "a" * 32
OTHER = "b" * 32


@pytest.fixture
def world(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git required for base verification")
    git = Path(git).resolve()
    root = tmp_path / "project"
    root.mkdir()
    source = root / "main.py"
    source.write_bytes(b"def f():\n    return 1\n")

    def run(*args):
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        return subprocess.check_output([str(git), "-C", str(root), *args], env=env, stderr=subprocess.DEVNULL)

    run("init")
    run("config", "core.autocrlf", "false")
    run("config", "user.name", "Test")
    run("config", "user.email", "test@example.invalid")
    run("config", "commit.gpgsign", "false")
    run("add", "main.py")
    run("commit", "-m", "fixture")
    base_commit = run("rev-parse", "HEAD").decode().strip()
    approved = {"version": 1, "worker": WORKER, "project": "app", "request_key": "prepare-1",
                "task_id": "task-1", "base_commit": base_commit,
                "instructions": "Return two instead of one.", "files": {"main.py": p.sha(source.read_bytes())},
                "budget_cents": 20}
    base = w.StaticReview({"app": w.Project(root.resolve(), ("main.py",))}, tmp_path / "artifacts")
    engine = Orchestrator(tmp_path / "queue.sqlite")
    engine.register("alice", WORKER, ["code.prepare"], ["app"])
    job_id = engine.propose("alice", approved["request_key"], "code.prepare", "app",
                            task_id=approved["task_id"], prepare_digest=p.manifest_digest(approved))
    engine.approve("alice", job_id)
    job = engine.claim("alice", WORKER, job_id=job_id)
    return git, source, approved, base, engine, job


def model_result():
    return {"review": json.dumps({"replacements": [{"file": "main.py", "source": "def f():\n    return 2\n"}]}),
            "estimated_cost_usd": .01}


def adapter(world, runner=None):
    git, _, approved, base, _, job = world
    return p.Prepare(base, sys.executable, git, approved, job["id"], runner=runner or (lambda *a: model_result()))


def test_model_writes_only_inert_artifact_with_verified_base(world):
    git, source, approved, base, engine, job = world
    original = source.read_bytes()
    seen = []
    def model(binary, budget, payload, checkpoint):
        seen.append(json.loads(payload))
        assert budget == .20
        return model_result()
    worker = adapter(world, model)
    outcome, ref = worker.run(job, lambda: None)
    assert outcome == "completed"
    raw = (base.artifacts / (ref.split(":")[1] + ".json")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ref.split(":")[1]
    bundle = json.loads(raw)
    assert bundle["base_commit"] == approved["base_commit"]
    assert bundle["manifest"] == p.manifest_digest(approved)
    assert bundle["replacements"]["main.py"].endswith("return 2\n")
    assert "+    return 2" in bundle["review_diffs"]["main.py"]
    assert seen[0]["task"] == approved["instructions"]
    assert source.read_bytes() == original
    assert len(list(base.artifacts.glob("*.reserved"))) == 1
    engine.report("alice", WORKER, job["id"], job["fence"], outcome=outcome, artifact=ref)
    assert engine.get("alice", job["id"])["state"] == "review"


def test_changed_source_refused_before_model(world):
    _, source, _, base, _, job = world
    source.write_text("changed = True", encoding="utf-8")
    worker = adapter(world, lambda *a: pytest.fail("must not call model"))
    with pytest.raises(w.Refused, match="source changed"):
        worker.run(job, lambda: None)
    assert not base.artifacts.exists()


def test_wrong_base_refused_before_spend(world):
    git, source, approved, base, _, job = world
    changed = {**approved, "base_commit": "0" * 40}
    spec = {**job["spec"], "prepare_digest": p.manifest_digest(changed)}
    worker = p.Prepare(base, sys.executable, git, changed, job["id"],
                       runner=lambda *a: pytest.fail("must not call model"))
    with pytest.raises(w.Refused, match="base commit"):
        worker.run({**job, "spec": spec}, lambda: None)


@pytest.mark.parametrize("change", [
    {"request_key": "other"}, {"worker": OTHER}, {"id": "b" * 32},
])
def test_exact_job_binding(world, change):
    _, _, _, base, _, job = world
    worker = adapter(world, lambda *a: pytest.fail("must not call model"))
    with pytest.raises(w.Refused, match="manifest"):
        worker.run({**job, **change}, lambda: None)
    assert not base.artifacts.exists()


def test_modified_instructions_change_digest_and_cannot_run(world):
    git, _, approved, base, _, job = world
    modified = {**approved, "instructions": "Different task."}
    worker = p.Prepare(base, sys.executable, git, modified, job["id"],
                       runner=lambda *a: pytest.fail("must not call model"))
    assert worker.digest != job["spec"]["prepare_digest"]
    with pytest.raises(w.Refused):
        worker.run(job, lambda: None)


def test_ambiguous_charge_reservation_survives_restart(world):
    _, _, _, base, _, job = world
    def fail(*args):
        raise OSError("provider failed")
    with pytest.raises(w.Halt):
        adapter(world, fail).run(job, lambda: None)
    assert len(list(base.artifacts.glob("*.reserved"))) == 1
    with pytest.raises(w.Halt, match="already reserved"):
        adapter(world, lambda *a: pytest.fail("do not retry inference")).run(job, lambda: None)


@pytest.mark.parametrize("rows", [
    [{"file": "../outside.py", "source": "x=1"}],
    [{"file": "new.py", "source": "x=1"}],
    [{"file": "main.py", "source": "def broken(:"}],
    [{"file": "main.py", "source": "x=1"}, {"file": "main.py", "source": "x=2"}],
    [],
])
def test_model_output_cannot_escape_allowlist_or_skip_validation(rows):
    with pytest.raises(w.Halt):
        p.replacements({"review": json.dumps({"replacements": rows}), "estimated_cost_usd": .01},
                       {"main.py": "x=0"}, .20)


def test_manifest_rejects_duplicate_keys_and_unsafe_paths(world, tmp_path):
    _, _, approved, _, _, _ = world
    with pytest.raises(ValueError):
        p.manifest({**approved, "files": {"../escape.py": "0" * 64}})
    file = tmp_path / "duplicate.json"
    file.write_text('{"version":1,"version":1}', encoding="utf-8")
    with pytest.raises(ValueError):
        p.load_manifest(file)


def test_targeted_claim_respects_owner_approval_and_keeps_other_jobs(tmp_path):
    engine = Orchestrator(tmp_path / "queue.sqlite")
    engine.register("alice", WORKER, ["code.prepare"], ["app"])
    first = engine.propose("alice", "first", "code.prepare", "app", priority=9)
    target = engine.propose("alice", "target", "code.prepare", "app", prepare_digest="a" * 64)
    engine.approve("alice", first)
    assert engine.claim("alice", WORKER, job_id=target) is None
    engine.approve("alice", target)
    assert engine.claim("alice", WORKER, job_id=target)["id"] == target
    assert engine.get("alice", first)["state"] == "queued"
    with pytest.raises(ServerRefused):
        engine.propose("alice", "target", "code.prepare", "app", prepare_digest="b" * 64)
    with pytest.raises(ServerRefused):
        engine.propose("alice", "review", "code.review", "app", prepare_digest="a" * 64)


def test_client_uses_only_exact_job_claim():
    class Target:
        job_id = "b" * 32
    class Transport:
        def call(self, action, **args):
            assert action == "claim" and args["job_id"] == Target.job_id
            return {"job": None}
    assert not w.Client(Transport(), WORKER, Target()).once()
