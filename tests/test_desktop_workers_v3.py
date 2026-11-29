"""W5b Desktop lifecycle and protected configuration tests."""
import json
import os
import threading
import time

import pytest

from desktop.infinito_desktop import workers, dpapi, places

TOKEN = "x" * 43
WORKER = "a" * 32


@pytest.fixture
def config(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "sample.py").write_text("x = 1", encoding="utf-8")
    return {"issuer": places.SERVER, "worker": WORKER,
            "projects": {"demo": {"root": str(project), "files": ["sample.py"]}},
            "artifacts": str(tmp_path / "results")}


@pytest.fixture
def store(tmp_path, config):
    # Fake protector for platform-independent lifecycle tests, not encryption.
    # Real DPAPI roundtrip below runs on Windows.
    value = workers.Credentials(tmp_path / "desktop", protect=lambda b: b[::-1],
                                unprotect=lambda b: b[::-1])
    value.save(config, TOKEN)
    return value


def wait_for(condition):
    deadline = time.monotonic() + 3
    while not condition() and time.monotonic() < deadline:
        time.sleep(.01)
    assert condition()


def test_credentials_validate_and_keep_separate_from_device_session(store, config):
    issuer, worker, adapter, token = store.load()
    assert issuer == places.SERVER and worker == WORKER and token == TOKEN
    assert "demo" in adapter.projects
    assert store.path.name == "worker.dpapi"
    assert b'"token"' not in store.path.read_bytes()
    with pytest.raises(ValueError):
        store.save({**config, "issuer": "https://other.example"}, TOKEN)
    assert store.load()[3] == TOKEN


def test_service_starts_only_on_request_and_stops_cleanly(store):
    started = threading.Event()

    class Client:
        def __init__(self, stop):
            self.stop = stop
        def serve(self):
            started.set()
            self.stop.wait(2)

    service = workers.Service(store.path.parent, credentials=store,
                              client_factory=lambda *a: Client(a[-1]))
    assert service.state == "stopped" and not started.is_set()
    assert service.start()
    assert started.wait(1)
    assert service.latch.exists()
    assert not service.start()
    second = workers.Service(store.path.parent, credentials=store)
    assert second.state == "needs_review"
    assert not second.start()
    service.stop()
    wait_for(lambda: not service.running)
    assert service.state == "stopped" and not service.latch.exists()


def test_interrupted_work_requires_review_and_no_automatic_replay(store):
    class Client:
        def serve(self):
            raise RuntimeError("network failure")
    service = workers.Service(store.path.parent, credentials=store, client_factory=lambda *a: Client())
    assert service.start()
    wait_for(lambda: not service.running)
    assert service.state == "needs_review" and service.latch.exists()
    assert not service.start()
    assert not service.remove()
    restarted = workers.Service(store.path.parent, credentials=store)
    assert restarted.state == "needs_review"
    assert not restarted.start()
    assert restarted.acknowledge_review()
    assert restarted.state == "stopped" and restarted.remove()
    assert not store.path.exists()


def test_configuration_cannot_change_during_execution(store, config):
    class Client:
        def __init__(self, stop):
            self.stop = stop
        def serve(self):
            self.stop.wait(2)
    service = workers.Service(store.path.parent, credentials=store,
                              client_factory=lambda *a: Client(a[-1]))
    assert service.start()
    try:
        with pytest.raises(ValueError):
            service.configure(config, TOKEN)
        assert not service.acknowledge_review()
        assert not service.remove()
    finally:
        service.stop()
        wait_for(lambda: not service.running)


@pytest.mark.skipif(os.name != "nt", reason="real DPAPI only on Windows")
def test_real_windows_worker_credential(tmp_path, config):
    store = workers.Credentials(tmp_path / "desktop")
    store.save(config, TOKEN)
    raw = store.path.read_bytes()
    assert TOKEN.encode() not in raw and b'"token"' not in raw
    assert dpapi.unprotect(raw).startswith(workers.PREFIX)
    assert store.load()[3] == TOKEN
    store.remove()
    assert not store.path.exists()
