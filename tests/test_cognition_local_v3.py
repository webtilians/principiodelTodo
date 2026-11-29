"""The local worker of M3, part A (cognition/local.py): work with a model on this PC only while INFINITO Desktop's
window is open, cut the moment it closes, and nothing kept from a unit that was cut.

Ollama is replaced by a small server on 127.0.0.1 that answers word by word, slowly, and says when the client went
away and when it was asked to unload the model. Whether the real Ollama stops when the client goes away is measured on
the PC, at the protocol's gate.
"""
import json
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cognition import local


class FakeOllama:
    def __init__(self, words=40, delay=0.05, status=200):
        self.words, self.delay, self.status = words, delay, status
        self.prompts, self.unloaded, self.gone = [], [], threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if body.get("keep_alive") == 0 and "prompt" not in body:
                    owner.unloaded.append(body["model"])
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return
                owner.prompts.append(body)
                self.send_response(owner.status)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                if owner.status != 200:
                    return
                try:
                    for index in range(owner.words):
                        self.wfile.write(json.dumps({"response": f"w{index} ", "done": False}).encode() + b"\n")
                        self.wfile.flush()
                        time.sleep(owner.delay)
                    self.wfile.write(json.dumps({"response": "", "done": True}).encode() + b"\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    owner.gone.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.close()


def publish(folder, open_=True, lease=10, reason=None, **extra):
    now = datetime.now().astimezone()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / local.RESOURCES).write_text(json.dumps({
        "version": 1, "open": open_, "reason": reason or ("Libre." if open_ else "Estás usando el PC."),
        "written_at": now.isoformat(timespec="seconds"),
        "lease_until": (now + timedelta(seconds=lease)).isoformat(timespec="seconds") if open_ else None, **extra}),
        encoding="utf-8")


def test_the_window_is_closed_unless_desktop_says_open_with_a_running_lease(tmp_path):
    assert local.window(tmp_path)[0] is False  # no file: Desktop is not lending the PC
    (tmp_path / local.RESOURCES).write_text("{broken", encoding="utf-8")
    assert local.window(tmp_path) == (False, "No sé si el PC está libre: no se pudo leer la ventana.")
    (tmp_path / local.RESOURCES).write_text(json.dumps({"version": 2, "open": True}), encoding="utf-8")
    assert local.window(tmp_path)[0] is False
    publish(tmp_path, open_=False, reason="Con batería: nunca trabaja así.")
    assert local.window(tmp_path) == (False, "Con batería: nunca trabaja así.")
    publish(tmp_path, lease=-1)
    assert local.window(tmp_path)[1] == "La ventana caducó: INFINITO Desktop no la ha renovado."
    publish(tmp_path)
    assert local.window(tmp_path) == (True, "Libre.")


def test_an_answer_comes_whole_while_the_window_stays_open(ollama):
    ollama.words = 10
    text = local.generate("llama3.1:8b", "hola", lambda: True, options={"temperature": 0}, base=ollama.base,
                          check_every=0.02)
    assert text == "".join(f"w{index} " for index in range(10))
    assert ollama.prompts[0]["stream"] is True and ollama.prompts[0]["options"] == {"temperature": 0}


def test_a_closing_window_cuts_the_answer_at_once_and_unloads_the_model(ollama):
    started = time.monotonic()
    closes_at = started + 0.3
    with pytest.raises(local.Cut):
        local.generate("llama3.1:8b", "hola", lambda: time.monotonic() < closes_at, base=ollama.base,
                       check_every=0.05)
    assert time.monotonic() - started < 1.5  # 40 words would take 2 seconds
    assert ollama.unloaded == ["llama3.1:8b"]
    assert ollama.gone.wait(3)  # the server saw the client go


def test_ollama_failing_or_far_away_is_an_error_not_an_answer(tmp_path):
    broken = FakeOllama(status=500)
    try:
        with pytest.raises(local.LocalError, match="http_500"):
            local.generate("m", "p", lambda: True, base=broken.base, check_every=0.02)
    finally:
        broken.close()
    with pytest.raises(local.LocalError, match="only_local"):
        local.generate("m", "p", lambda: True, base="http://example.com:11434")
    with pytest.raises(local.LocalError, match="unreachable"):
        local.generate("m", "p", lambda: True, base="http://127.0.0.1:9")


def test_it_never_works_while_the_engine_is_paused(tmp_path, ollama):
    (tmp_path / "PAUSED").write_text("2026-11-29", encoding="utf-8")
    publish(tmp_path / "desktop")
    kept = []
    said = local.run([local.Unit("a", "p")], "m", lambda unit, text: kept.append(unit.key), cognition=tmp_path,
                     desktop=tmp_path / "desktop", base=ollama.base)
    assert said["stopped"] == "El motor está en pausa." and kept == [] and ollama.prompts == []


def test_with_the_window_closed_it_asks_for_it_and_waits(tmp_path, ollama):
    desktop = tmp_path / "desktop"
    publish(desktop, open_=False, reason="Esperando a que no uses el PC durante 10 minutos.")
    said = local.run([local.Unit("a", "p")], "m", lambda unit, text: None, cognition=tmp_path, desktop=desktop,
                     base=ollama.base)
    assert said == {"done": 0, "cut": 0, "stopped": "Esperando a que no uses el PC durante 10 minutos."}
    assert json.loads((desktop / local.WANTED).read_text(encoding="utf-8"))["by"] == "cognition"
    assert ollama.prompts == []


def test_every_unit_done_is_kept_once_and_the_request_ends(tmp_path, ollama):
    desktop = tmp_path / "desktop"
    publish(desktop)
    kept, log = [], tmp_path / "local.jsonl"
    ollama.words = 3
    said = local.run([local.Unit("a", "p1"), local.Unit("b", "p2", system="s")], "m",
                     lambda unit, text: kept.append((unit.key, text)), cognition=tmp_path, desktop=desktop,
                     base=ollama.base, log=log, check_every=0.02)
    assert said == {"done": 2, "cut": 0, "stopped": None}
    assert kept == [("a", "w0 w1 w2 "), ("b", "w0 w1 w2 ")] and ollama.prompts[1]["system"] == "s"
    assert not (desktop / local.WANTED).exists()
    assert [json.loads(line)["event"] for line in log.read_text(encoding="utf-8").splitlines()] == [
        "start", "done", "start", "done"]


def test_a_unit_cut_keeps_nothing_and_the_log_says_when_the_person_came_back(tmp_path, ollama):
    desktop = tmp_path / "desktop"
    publish(desktop)
    kept, log = [], tmp_path / "local.jsonl"

    def close_soon():
        time.sleep(0.3)
        publish(desktop, open_=False, returned_at="2026-12-01T02:10:03+01:00")

    threading.Thread(target=close_soon, daemon=True).start()
    said = local.run([local.Unit("a", "p"), local.Unit("b", "p")], "m", lambda unit, text: kept.append(unit.key),
                     cognition=tmp_path, desktop=desktop, base=ollama.base, log=log, check_every=0.05)
    assert said == {"done": 0, "cut": 1, "stopped": "Estás usando el PC."} and kept == []
    cut = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert cut["event"] == "cut" and cut["unit"] == "a" and cut["returned_at"] == "2026-12-01T02:10:03+01:00"


def test_it_keeps_going_until_every_unit_is_done(tmp_path, monkeypatch):
    desktop = tmp_path / "desktop"
    publish(desktop, open_=False)
    answers = iter(["uno", "dos"])
    monkeypatch.setattr(local, "generate", lambda *args, **kwargs: next(answers))
    waited, kept = [], []

    def sleep(seconds):
        waited.append(seconds)
        publish(desktop)  # the person left: the window opens

    said = local.keep_going([local.Unit("a", "p"), local.Unit("b", "p")], "m",
                            lambda unit, text: kept.append((unit.key, text)), cognition=tmp_path, desktop=desktop,
                            wait=30, sleep=sleep)
    assert kept == [("a", "uno"), ("b", "dos")] and waited == [30] and said["done"] == 2
    assert not (desktop / local.WANTED).exists()


def test_asking_windows_to_stay_awake_never_fails():
    with local.awake():
        pass
