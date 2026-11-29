"""W5a: deterministic client protocol tests, no real network or subprocess."""
import hashlib
import json
from pathlib import Path

import pytest

from src.infinito3 import worker_client as w
from src.infinito3.worker_orchestrator import Orchestrator

WORKER = "a" * 32
OTHER = "b" * 32


class FakeTransport:
    def __init__(self, path):
        self.now = 1000
        self.engine = Orchestrator(path, clock=lambda: self.now)
        self.engine.register("alice", WORKER, ["code.review", "code.prepare"], ["app"])
        self.calls = []
        self.lose_claim = False
        self.lose_report = False
        self.lose_heartbeat = False

    def enqueue(self, key="request", capability="code.review", approve=True):
        job = self.engine.propose("alice", key, capability, "app")
        if approve:
            self.engine.approve("alice", job)
        return job

    def call(self, action, **args):
        self.calls.append((action, dict(args)))
        if action == "claim":
            result = self.engine.claim("alice", WORKER, **args)
            if self.lose_claim:
                raise w.Temporary("lost claim response")
            return {"job": result}
        if action == "heartbeat":
            if self.lose_heartbeat:
                raise w.Temporary("lost heartbeat response")
            until = self.engine.heartbeat("alice", WORKER, **args)
            return {"lease_until": until, "server_now": self.now}
        if action == "report":
            result = self.engine.report("alice", WORKER, **args)
            if self.lose_report:
                self.lose_report = False
                raise w.Temporary("lost report response")
            return {"job": result}
        raise AssertionError(action)


@pytest.fixture
def world(tmp_path):
    transport = FakeTransport(tmp_path / "queue.sqlite")
    root = tmp_path / "project"
    root.mkdir()
    source = root / "main.py"
    source.write_text("raise RuntimeError('must never execute')\n", encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    review = w.StaticReview({"app": w.Project(root, ("main.py",))}, artifacts)
    client = w.Client(transport, WORKER, review, clock=lambda: transport.now)
    return transport, client, source, artifacts


def test_real_local_static_review_and_verified_dependency(world):
    transport, client, source, artifacts = world
    identifier = transport.enqueue(approve=False)
    assert client.once() is False
    assert not artifacts.exists()
    transport.engine.approve("alice", identifier)
    original = source.read_bytes()
    assert client.once()
    row = transport.engine.get("alice", identifier)
    assert row["state"] == "review"
    digest = row["result"]["artifact"].split(":")[1]
    raw = (artifacts / (digest + ".json")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    data = json.loads(raw)
    assert data["files"] == [{"file": "main.py", "sha256": hashlib.sha256(original).hexdigest(),
                              "syntax": "valid"}]
    assert source.read_bytes() == original
    assert original not in raw
    transport.engine.verify("alice", identifier, accepted=True)
    assert transport.engine.get("alice", identifier)["state"] == "succeeded"


def test_invalid_syntax_reports_failure_without_running_source(world):
    transport, client, source, _ = world
    identifier = transport.enqueue()
    source.write_text("def broken(:\n", encoding="utf-8")
    assert client.once()
    assert transport.engine.get("alice", identifier)["result"]["outcome"] == "failed"


def test_no_unapproved_capability_execution(world):
    transport, client, _, artifacts = world
    identifier = transport.enqueue(capability="code.prepare")
    assert client.once()
    assert transport.engine.get("alice", identifier)["result"] == {"outcome": "failed", "artifact": None}
    assert not artifacts.exists()


def test_ambiguous_claim_does_not_execute_or_repeat(world):
    transport, client, _, artifacts = world
    identifier = transport.enqueue()
    transport.lose_claim = True
    with pytest.raises(w.Halt, match="claim acknowledgement"):
        client.once()
    assert [a for a, _ in transport.calls] == ["claim"]
    assert not artifacts.exists()
    transport.now += 31
    assert transport.engine.get("alice", identifier)["state"] == "uncertain"


def test_revocation_or_connection_loss_before_work_stops(world):
    transport, client, _, artifacts = world
    identifier = transport.enqueue()
    transport.lose_heartbeat = True
    with pytest.raises(w.Halt, match="heartbeat"):
        client.once()
    assert [a for a, _ in transport.calls] == ["claim", "heartbeat"]
    assert not artifacts.exists()
    transport.now += 31
    assert transport.engine.get("alice", identifier)["state"] == "uncertain"


def test_lost_report_ack_retries_identical_report_not_execution(world):
    transport, client, _, artifacts = world
    identifier = transport.enqueue()
    transport.lose_report = True
    assert client.once()
    reports = [args for action, args in transport.calls if action == "report"]
    assert len(reports) == 2 and reports[0] == reports[1]
    assert len(list(artifacts.glob("*.json"))) == 1
    assert transport.engine.get("alice", identifier)["state"] == "review"


def test_stale_lease_stops_at_checkpoint(world):
    transport, client, _, _ = world
    identifier = transport.enqueue()

    class Slow:
        def run(self, job, checkpoint):
            transport.now += 31
            checkpoint()
            pytest.fail("must not continue")

    client.adapter = Slow()
    with pytest.raises(w.Halt, match="lease expired"):
        client.once()
    assert not any(action == "report" for action, _ in transport.calls)
    assert transport.engine.get("alice", identifier)["state"] == "uncertain"


def test_cooperative_heartbeat_renews_before_original_deadline(world):
    transport, client, _, _ = world
    identifier = transport.enqueue()

    class Slow:
        def run(self, job, checkpoint):
            for _ in range(7):
                transport.now += 5
                checkpoint()
            return "completed", "sha256:abc"

    client.adapter = Slow()
    assert client.once()
    assert len([a for a, _ in transport.calls if a == "heartbeat"]) == 8
    assert transport.engine.get("alice", identifier)["state"] == "review"


def test_mismatched_worker_identity_never_executes(world):
    transport, client, _, artifacts = world
    transport.enqueue()
    client.worker = OTHER
    with pytest.raises(w.Halt, match="claimed job"):
        client.once()
    assert not artifacts.exists()


def test_stop_before_claim(world):
    transport, client, _, _ = world
    client.stop.set()
    assert client.once() is False
    assert not transport.calls


def test_local_path_bounds_and_artifact_placement(world):
    _, _, source, artifacts = world
    with pytest.raises(ValueError):
        w.StaticReview({"app": w.Project(source.parent, ("../outside.py",))}, artifacts)
    with pytest.raises(ValueError):
        w.StaticReview({"app": w.Project(source.parent, ("main.py",))}, source.parent / "output")
    with pytest.raises(ValueError):
        w.StaticReview({"app": w.Project(source.parent, (str(source),))}, artifacts)


def test_symlink_and_oversized_source_rejected(world, tmp_path):
    transport, client, source, artifacts = world
    source.write_bytes(b"x" * (w.MAX_FILE + 1))
    first = transport.enqueue()
    assert client.once()
    assert transport.engine.get("alice", first)["result"]["outcome"] == "failed"
    source.unlink()
    outside = tmp_path / "outside.py"
    outside.write_text("print('not approved')", encoding="utf-8")
    try:
        source.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink unavailable")
    second = transport.enqueue("second")
    assert client.once()
    assert transport.engine.get("alice", second)["result"]["outcome"] == "failed"
    assert not artifacts.exists()


@pytest.mark.parametrize("url", [
    "http://example.test", "https://user:pass@example.test", "https://example.test/path",
    "https://example.test?x=y", "https://example.test#fragment", "https://example.test/ ",
])
def test_https_origin_validation(url):
    with pytest.raises(ValueError):
        w.endpoint(url)


def test_redirect_refused_and_token_not_in_url():
    assert w.endpoint("https://example.test/") == "https://example.test/api/workers/v1"
    assert w.NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.test") is None
    transport = w.Transport("https://example.test", "a" * 43)
    assert "a" * 43 not in transport.url
