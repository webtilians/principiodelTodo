"""W5b Desktop worker: independent DPAPI configuration and cooperative background lifecycle.

Only the deterministic review adapter runs persistently. Model calls require the
separate explicitly budgeted one-shot CLI. No automatic start or restart.
"""
import json
import os
from pathlib import Path
import tempfile
import threading

from . import dpapi, places

try:
    from infinito3 import worker_client
except ModuleNotFoundError:
    from src.infinito3 import worker_client

FILE = "worker.dpapi"
LATCH = "worker-active"
PREFIX = b"INFINITO worker v1\0"


class Credentials:
    def __init__(self, folder, protect=dpapi.protect, unprotect=dpapi.unprotect):
        self.path = Path(folder) / FILE
        self.protect, self.unprotect = protect, unprotect

    def save(self, config, token):
        issuer, _, _ = worker_client.config_from_data(config)
        # Desktop uses the known INFINITO server only. Never forward this token
        # to an origin selected by remote instructions or a config import.
        if worker_client.endpoint(issuer) != worker_client.endpoint(places.SERVER):
            raise ValueError("unexpected worker server")
        if not isinstance(token, str) or not worker_client.TOKEN.fullmatch(token):
            raise ValueError("invalid worker credential")
        raw = json.dumps({"config": config, "token": token}, allow_nan=False).encode()
        if len(raw) > 65536:
            raise ValueError("configuration too large")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sealed = self.protect(PREFIX + raw)
        fd, name = tempfile.mkstemp(prefix=".worker-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(sealed)
                out.flush()
                os.fsync(out.fileno())
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def load(self):
        raw = self.unprotect(self.path.read_bytes())
        if not raw.startswith(PREFIX) or len(raw) > 65536 + len(PREFIX):
            raise ValueError("invalid protected worker configuration")
        data = json.loads(raw[len(PREFIX):])
        if not isinstance(data, dict) or set(data) != {"config", "token"}:
            raise ValueError("invalid protected worker configuration")
        issuer, worker, adapter = worker_client.config_from_data(data["config"])
        if worker_client.endpoint(issuer) != worker_client.endpoint(places.SERVER):
            raise ValueError("unexpected worker server")
        if not isinstance(data["token"], str) or not worker_client.TOKEN.fullmatch(data["token"]):
            raise ValueError("invalid worker credential")
        return issuer, worker, adapter, data["token"]

    def remove(self):
        self.path.unlink(missing_ok=True)


class Service:
    def __init__(self, folder, credentials=None, client_factory=None):
        self.folder = Path(folder)
        self.credentials = credentials or Credentials(folder)
        self.latch = self.folder / LATCH
        self.client_factory = client_factory or self._client
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = None
        self._state = "needs_review" if self.latch.exists() else "stopped"

    @staticmethod
    def _client(issuer, worker, adapter, token, stop):
        return worker_client.Client(worker_client.Transport(issuer, token), worker, adapter, stop=stop)

    @property
    def state(self):
        with self.lock:
            return self._state

    @property
    def running(self):
        with self.lock:
            return bool(self.thread and self.thread.is_alive())

    def configure(self, config, token):
        with self.lock:
            if self._state != "stopped" or self.latch.exists() or (self.thread and self.thread.is_alive()):
                raise ValueError("stop and reconcile worker before configuring")
            self.credentials.save(config, token)

    def start(self):
        with self.lock:
            if self._state != "stopped" or (self.thread and self.thread.is_alive()):
                return False
            if self.latch.exists():
                self._state = "needs_review"
                return False
            issuer, worker, adapter, token = self.credentials.load()
            self.folder.mkdir(parents=True, exist_ok=True)
            # A durable exclusive marker is created before the first request.
            # If Windows or Desktop crashes, never restart until an owner checks
            # server state. Also prevents a second instance in the same folder.
            try:
                with self.latch.open("x", encoding="ascii") as marker:
                    marker.write("Review the owner queue before restarting.\n")
                    marker.flush()
                    os.fsync(marker.fileno())
            except FileExistsError:
                self._state = "needs_review"
                return False
            stop = threading.Event()
            self.stop_event = stop
            self._state = "running"

            def run():
                clean = False
                try:
                    client = self.client_factory(issuer, worker, adapter, token, stop)
                    client.serve()
                    clean = stop.is_set()
                except Exception:
                    # Never log exceptions or inputs; they may include private data.
                    clean = False
                finally:
                    with self.lock:
                        if clean:
                            try:
                                self.latch.unlink()
                            except OSError:
                                clean = False
                        self._state = "stopped" if clean else "needs_review"

            self.thread = threading.Thread(target=run, daemon=True, name="INFINITO-worker")
            try:
                self.thread.start()
            except RuntimeError:
                self._state = "needs_review"
                raise
            return True

    def stop(self):
        with self.lock:
            if self.stop_event is not None:
                self.stop_event.set()
            if self._state == "running":
                self._state = "stopping"

    def acknowledge_review(self):
        """Local operator explicitly checked the server queue and stopped all executors."""
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False
            self.latch.unlink(missing_ok=True)
            self._state = "stopped"
            return True

    def remove(self):
        with self.lock:
            if self._state != "stopped" or self.latch.exists() or (self.thread and self.thread.is_alive()):
                return False
            self.credentials.remove()
            return True
