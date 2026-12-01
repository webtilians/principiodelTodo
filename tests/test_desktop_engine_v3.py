"""F1 of docs/INFINITO_COGNITION_ACTIVATION_ADR_2026-12-01.md: the cognitive engine switched on from INFINITO Desktop
(desktop/infinito_desktop/engine.py, cognition/ollama.py), with no console.

What is tested: the engine's own commands run in the app and what they say comes back to its window; a version the
page asks for is used only if it is the one the person saw; the steps say what is missing and offer the button that
moves it on; the local models are checked against this PC (RAM, graphics card, disk) and the catalogue's one made from
its base keeps its context; a scheduled task Desktop did not make is never replaced unseen; the task Windows gets runs
the app itself; and the memory page says when the PC has gone quiet. Nothing here needs Windows, a network or a model.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cognition import config as settings
from cognition import ollama, profiles
from desktop.infinito_desktop import engine
from desktop.infinito_desktop.engine import FAIL, OK, TODO, WARN
from src.infinito3 import remote_cognition_profile as page

def policy(**changes):
    found = json.loads(json.dumps(page.DEFAULT_POLICY))
    found.update(changes)
    return found


def cloud():
    found = policy(mode="cloud", payment="byok", monthly_limit_eur=5)
    for role in page.ROLES:
        found["routes"][role] = [{"provider": "deepseek", "model": "deepseek-chat", "price_in": 0.3, "price_out": 1.2,
                                  "max_input_chars": 200000, "max_output": 8000, "timeout": 300}]
    return found


class FakeInfinito:
    """The memory page, as the engine's two profile tools see it (as in tests/test_cognition_profiles_web_v3.py)."""

    def __init__(self, asked):
        self.asked, self.told = asked, []

    def __call__(self, tool, **arguments):
        if tool == "cognition_profile":
            return json.dumps(self.asked)
        if tool == "cognition_profile_report":
            self.told.append(arguments["state"])
            return json.dumps({"requested_version": self.asked["version"]})
        raise AssertionError(tool)

PROGRAM = r"C:\Program Files\INFINITO Desktop\INFINITO Desktop.exe"


@pytest.fixture
def engine_home(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_COGNITION_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def page_asks(monkeypatch):
    from cognition.infinito import Infinito

    fake = FakeInfinito({"version": 2, "policy": page.validate(policy()), "at": "2026-12-01T15:00:00+00:00"})
    monkeypatch.setattr(Infinito, "call", lambda self, tool, **arguments: fake(tool, **arguments))
    return fake


def facts(**changes):
    found = {"server": "https://infinitomemory.com", "signed": True, "request": {"version": 0, "applied_version": 0,
             "profile": None, "problem": None, "at": None}, "applied": None, "legacy_ready": False,
             "describe_applied": "Configuración clásica.", "describe_pending": None, "authorized": False,
             "cap_today": 0.5, "paused": False, "needs_local": [], "missing_keys": [], "ollama": None,
             "ollama_app": None, "hardware": {"ram_gb": 31.5, "vram_gb": 8.0, "free_gb": 200.0},
             "tasks": {"hourly": None, "night": None}, "program": PROGRAM, "night_hour": None}
    found.update(changes)
    return found


def step(found, key):
    return next(item for item in engine.view(found) if item.key == key)


# --- the engine's commands, in the app ----------------------------------------------------------------------------

def test_a_command_says_its_words_to_the_window_and_never_to_a_console(engine_home, page_asks, capsys):
    from cognition.__main__ import main

    said = []
    assert main(["profile", "pull"], out=said) == 0
    assert "pide la versión 2" in said[0] and capsys.readouterr().out == ""
    asked = engine.read_request()
    assert asked["version"] == 2 and asked["applied_version"] == 0 and asked["problem"] is None
    assert asked["profile"]["routes"]["supervisor"][0]["model"] == "qwen3.8-motor"


def test_only_the_version_the_person_saw_is_used(engine_home, page_asks):
    from cognition.__main__ import main

    said = []
    assert main(["profile", "pull", "--apply", "--version", "1"], out=said) == 2  # the page asks for 2 now
    assert "ya pide la versión 2" in said[-1] and settings.load(engine_home).get("execution_profile") is None
    done, sentence = engine.act("apply:2", {})
    assert done and sentence == engine.DONE["apply"]
    assert settings.load(engine_home)["profile_source"]["version"] == 2 and page_asks.told[-1]["applied_version"] == 2
    assert engine.act("decline:x", {}) == (False, "No sé qué versión era.")


def test_a_command_that_breaks_is_said_never_raised():
    def broken(argv, out):
        out.append("empezando")
        raise RuntimeError("boom")

    assert engine.run(["tick"], broken) == (1, "empezando\nNo se pudo (RuntimeError).")
    assert engine.read_request(lambda argv: (2, "No se pudo leer lo que pide tu página: not_signed_in")) == \
        {"error": "not_signed_in"}
    assert engine.read_request(lambda argv: (0, "esto no es json")) == {"error": "respuesta ilegible"}


def test_without_a_session_an_engine_error_comes_back_as_words(engine_home):
    code, said = engine.run(["profile", "pull", "--json"])
    assert code == 2 and "not_signed_in" in said


def test_the_app_runs_the_engine_it_carries(engine_home, capsys):
    from desktop.infinito_desktop.__main__ import main

    assert main(["--engine", "verify"]) == 0 and "íntegro" in capsys.readouterr().out
    assert main(["--engine", "status", "--json"]) == 0 and json.loads(capsys.readouterr().out)["live"] is False


# --- the steps ------------------------------------------------------------------------------------------------------

def test_someone_who_starts_from_nothing_sees_every_step_and_the_first_button():
    steps = engine.view(facts(signed=False, request=None))
    assert [item.key for item in steps] == ["connect", "profile", "permission", "tasks", "pause"]
    assert steps[0].state == TODO and steps[0].actions == [("Conectar", "connect")]
    assert steps[0].title.startswith("1. ") and steps[3].title.startswith("4. ") and steps[4].title == "Pausa"
    assert "contraseña no se escribe" in steps[0].sentence
    assert steps[2].state == TODO and not steps[2].actions  # nothing to give permission for yet


def test_a_version_from_the_page_is_shown_with_its_buttons_and_one_that_cannot_be_used_says_why():
    profile = profiles.from_policy(page.validate(policy()))
    pending = facts(request={"version": 3, "applied_version": 2, "profile": profile, "problem": None, "at": None},
                    describe_pending=engine.describe(profile, {}))
    shown = step(pending, "profile")
    assert shown.state == WARN and "versión 3" in shown.sentence and "qwen3.8-motor (en tu PC)" in shown.sentence
    assert ("Usar esta versión", "apply:3") in shown.actions and ("Rechazarla", "decline:3") in shown.actions
    broken = step(facts(request={"version": 4, "applied_version": 2, "profile": None, "problem": "hybrid needs",
                                 "at": None}), "profile")
    assert broken.state == FAIL and "hybrid needs" in broken.sentence and ("Rechazarla", "decline:4") in broken.actions
    nothing = step(facts(), "profile")
    assert nothing.state == TODO and nothing.actions[0][1].endswith("/memory?view=cognition_profile")
    unread = step(facts(request={"error": "transport_error"}), "profile")
    assert unread.state == WARN and ("Comprobar otra vez", "refresh") in unread.actions


def test_what_a_profile_uses_in_the_persons_words():
    local = profiles.from_policy(page.validate(policy()))
    assert engine.local_models(local, {}) == ["qwen3.8-motor"]
    said = engine.describe(local, {})
    assert "Observador, investigador, supervisor y línea base: qwen3.8-motor (en tu PC)" in said and "sin gasto en dinero" in said.lower() and "4–8 h" in said
    byok = profiles.from_policy(cloud())
    assert engine.local_models(byok, {}) == [] and "deepseek-chat (DeepSeek)" in engine.describe(byok, {})
    assert "hasta 5 € al mes" in engine.describe(byok, {})
    assert engine.missing_keys(byok, {}, {}) == [("DeepSeek", "DEEPSEEK_API_KEY")]
    assert engine.missing_keys(byok, {}, {"DEEPSEEK_API_KEY": "x"}) == []
    legacy = {"roles": {role: {"provider": "openai", "model": "qwen3.7-plus",
                               "base_url": "https://ws-1.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"}
                        for role in engine.ROLES}, "night_hours": [4, 8]}
    assert "Qwen (Alibaba)" in engine.describe(None, legacy) and engine.night_hour(None, legacy) == 4
    assert engine.night_hour(local, {}) == 4 and engine.night_hour(dict(byok, frequency="daily"), {}) is None
    assert engine._host("http://[::1]:11434/v1") == ("::1", 11434)


def test_permission_says_what_it_may_spend_and_a_missing_key():
    free = step(facts(applied={"payment": "free", "monthly_limit_eur": 0}), "permission")
    assert free.state == TODO and "No gasta dinero" in free.sentence and free.actions == [("Dar permiso", "authorize")]
    byok = facts(applied={"payment": "byok", "monthly_limit_eur": 5}, authorized=True, cap_today=1.0,
                 missing_keys=[("DeepSeek", "DEEPSEEK_API_KEY")])
    given = step(byok, "permission")
    assert given.state == WARN and "1 € hoy y 5 € al mes" in given.sentence and "DeepSeek" in given.sentence
    assert given.actions == [("Retirar el permiso", "deauthorize")]
    assert "5 € al mes" in engine.consent(byok) and "Puedes retirarlo" in engine.consent(byok)


# --- the local models -----------------------------------------------------------------------------------------------

def test_ollama_missing_closed_or_ready():
    needs = dict(needs_local=["qwen3.8-motor"])
    missing = step(facts(**needs), "local")
    assert missing.state == TODO and ("Descargar Ollama", f"open:{engine.OLLAMA_DOWNLOAD}") in missing.actions
    closed = step(facts(ollama_app=r"C:\x\ollama app.exe", **needs), "local")
    assert closed.state == WARN and ("Abrir Ollama", "start_ollama") in closed.actions
    ready = step(facts(ollama={"qwen3.8-motor:latest"}, **needs), "local")
    assert ready.state == OK and "ya tiene qwen3.8-motor" in ready.sentence
    assert all(item.key != "local" for item in engine.view(facts()))  # no local model, nothing installed: no step


def test_a_model_is_checked_against_this_pc_and_a_better_one_recommended():
    enriques = {"ram_gb": 31.5, "vram_gb": 8.0, "free_gb": 207.3}  # 32 GB of RAM, RTX 4060, 01/12/2026
    assert engine.fits("qwen3.8-motor", enriques) == (True, "cabe en la RAM, pero irá lento sin una gráfica grande")
    assert engine.fits("llama3.1:8b", enriques) == (True, "cabe en tu gráfica")
    small = {"ram_gb": 15.8, "vram_gb": None, "free_gb": 50.0}
    assert engine.fits("qwen3.8-motor", small)[0] is False and engine.recommended(small) == ["llama3.1:8b"]
    full = {"ram_gb": 64.0, "vram_gb": 24.0, "free_gb": 10.0}
    assert engine.fits("qwen3.8-motor", full) == (False, "ocupa ≈17,7 GB y quedan 10 GB libres")
    assert engine.fits("qwen3.8-motor", {})[0] is None and engine.fits("otro", enriques)[0] is None
    shown = step(facts(needs_local=["qwen3.8-motor"], ollama={"llama3.1:8b"}, hardware=small), "local")
    assert shown.state == FAIL and "te recomiendo llama3.1:8b" in shown.sentence
    assert not any(action.startswith("pull:") for _, action in shown.actions)  # what does not fit is not offered
    assert ("Quitar llama3.1:8b", "remove:llama3.1:8b") not in shown.actions  # the one recommended is kept
    fine = step(facts(needs_local=["qwen3.8-motor"], ollama={"llama3.1:8b"}), "local")
    assert ("Descargar qwen3.8-motor", "pull:qwen3.8-motor") in fine.actions
    assert ("Quitar llama3.1:8b", "remove:llama3.1:8b") in fine.actions and "31,5 GB de RAM" in fine.sentence


def test_the_hardware_never_takes_what_it_cannot_read_as_enough():
    found = engine.hardware(lambda: 31.49, lambda: None, lambda: (_ for _ in ()).throw(OSError()))
    assert found == {"ram_gb": 31.5, "vram_gb": None, "free_gb": None}


class Answer:
    def __init__(self, lines, status=200):
        self.lines, self.status = [json.dumps(line).encode() + b"\n" for line in lines], status

    def __iter__(self):
        return iter(self.lines)


class Connection:
    def __init__(self, answer):
        self.answer, self.sent, self.closed = answer, [], False

    def request(self, method, path, body=None, headers=None):
        self.sent.append((method, path, json.loads(body)))

    def getresponse(self):
        return self.answer

    def close(self):
        self.closed = True


def test_a_download_tells_how_it_goes_and_stops_when_asked():
    seen = []
    connection = Connection(Answer([{"status": "pulling manifest"}, {"status": "pulling a1", "total": 200,
                                                                       "completed": 50}, {"status": "success"}]))
    assert ollama.pull("llama3.1:8b", lambda *said: seen.append(said), lambda: False, lambda: connection) == \
        (True, "llama3.1:8b ya está en este PC.")
    assert seen == [(None, "pulling manifest"), (0.25, "pulling a1"), (None, "success")] and connection.closed
    assert connection.sent == [("POST", "/api/pull", {"model": "llama3.1:8b", "stream": True})]
    stopped = Connection(Answer([{"status": "pulling a1", "total": 2, "completed": 1}]))
    assert ollama.pull("x", lambda *said: None, lambda: True, lambda: stopped) == (False, "Descarga cancelada.")
    refused = Connection(Answer([{"error": "pull model manifest: file does not exist"}]))
    assert ollama.pull("x", lambda *said: None, lambda: False, lambda: refused)[1].startswith("Ollama: pull model")
    assert ollama.models(lambda path: {"models": [{"name": "qwen3.8-motor"}, {"name": "llama3.1:8b"}]}) == \
        {"qwen3.8-motor:latest", "llama3.1:8b"}
    assert ollama.models(lambda path: (_ for _ in ()).throw(OSError())) is None


def test_the_engines_model_is_made_from_its_base_with_its_context_and_only_if_it_fits():
    pulled, posted = [], []

    def puller(model, progress, stop):
        pulled.append(model)
        return True, "ok"

    def post(path, body, method="POST"):
        posted.append((method, path, body))
        return 200, {"status": "success"}

    assert ollama.install("qwen3.8-motor", lambda *said: None, lambda: False, 200.0, puller, post) == \
        (True, "qwen3.8-motor ya está en este PC.")
    assert pulled == ["qwen3.8:27b"]  # not in Ollama's library: its base, then made here
    assert posted == [("POST", "/api/create", {"model": "qwen3.8-motor", "from": "qwen3.8:27b",
                                               "parameters": {"num_ctx": 40960}, "stream": False})]
    assert ollama.install("qwen3.8-motor", lambda *said: None, lambda: False, 12.0, puller, post)[0] is False
    assert len(pulled) == 1  # refused before downloading anything
    assert ollama.install("llama3.1:8b", lambda *said: None, lambda: False, None, puller, post) == (True, "ok")
    assert ollama.remove("llama3.1:8b", post)[0] and posted[-1] == ("DELETE", "/api/delete", {"model": "llama3.1:8b"})
    assert ollama.remove("lain-qwen7b", post) == (False, "Desde aquí solo se quitan los modelos del catálogo de "
                                                         "INFINITO.")


def test_a_button_only_downloads_what_the_configuration_asks_for():
    got = []
    puller = lambda model, progress, stop, found: got.append((model, found)) or (True, "hecho")  # noqa: E731
    assert engine.act("pull:qwen3.8-motor", facts(), puller=puller) == \
        (False, "Ese modelo no lo pide tu configuración: elígelo antes en tu página.")
    ready = facts(needs_local=["qwen3.8-motor"])
    assert engine.act("pull:qwen3.8-motor", ready, puller=puller) == (True, "hecho")
    assert got == [("qwen3.8-motor", ready["hardware"])]
    assert engine.act("remove:llama3.1:8b", ready, remover=lambda model: (True, model)) == (True, "llama3.1:8b")
    assert engine.act("format_disk", ready) == (False, "No sé hacer eso.")


# --- the scheduled tasks --------------------------------------------------------------------------------------------

def test_the_tasks_run_the_app_itself_or_this_checkouts_launcher(tmp_path):
    assert engine.task_command(True, PROGRAM) == (PROGRAM, "--engine tick", str(Path(PROGRAM).parent))
    here = Path(engine.__file__).resolve()
    program, arguments, folder = engine.task_command(False, str(tmp_path / "python.exe"), here)
    assert arguments.endswith('infinito-desktop.pyw" --engine tick') and folder.endswith("desktop")


def test_the_task_is_every_hour_and_the_nights_wakes_the_pc():
    hourly = engine.task_xml(PROGRAM, "--engine tick", r"C:\x & y")
    assert "<Interval>PT1H</Interval>" in hourly and "<WakeToRun>false</WakeToRun>" in hourly
    assert "<StartWhenAvailable>true</StartWhenAvailable>" in hourly  # a missed hour runs when the PC is back
    assert "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>" in hourly  # never two at once
    assert r"C:\x &amp; y" in hourly
    night = engine.task_xml(PROGRAM, "--engine tick", "C:\\", 4)
    assert "T04:00:00" in night and "<WakeToRun>true</WakeToRun>" in night and "PT1H" not in night
    assert engine.read_task(hourly) == {"program": PROGRAM, "arguments": "--engine tick"}
    assert engine.is_ours(engine.read_task(hourly), PROGRAM.upper())
    assert not engine.is_ours({"program": r"C:\Python311\pythonw.exe", "arguments": "-m cognition tick"}, PROGRAM)
    assert engine.read_task("not xml") is None


def test_a_task_desktop_did_not_make_is_never_replaced_unseen():
    enriques = {"program": r"C:\Python311\pythonw.exe", "arguments": "-m cognition tick"}
    ours = {"program": PROGRAM, "arguments": "--engine tick"}
    foreign = step(facts(tasks={"hourly": enriques, "night": enriques}, night_hour=4), "tasks")
    assert foreign.state == WARN and "-m cognition tick" in foreign.sentence
    assert foreign.actions == [("Sustituirla", "replace_tasks")]
    night_only = step(facts(tasks={"hourly": None, "night": enriques}), "tasks")
    assert night_only.state == WARN and "(noche)" in night_only.sentence
    assert step(facts(), "tasks").actions == [("Programarla", "install_tasks")]
    missing_night = step(facts(tasks={"hourly": ours, "night": None}, night_hour=4), "tasks")
    assert missing_night.state == TODO and "4:00" in missing_night.sentence
    done = step(facts(tasks={"hourly": ours, "night": ours}, night_hour=4), "tasks")
    assert done.state == OK and "de noche desde las 4:00" in done.sentence


def test_installing_the_tasks_hands_windows_the_xml_and_takes_away_a_night_no_longer_wanted():
    calls, files = [], []

    def schtasks(*arguments):
        calls.append(arguments)
        if arguments[0] == "/create":
            files.append(Path(arguments[arguments.index("/xml") + 1]).read_text(encoding="utf-16"))
            return 0, b""
        if arguments[0] == "/query":
            return 0, engine.task_xml(PROGRAM, "--engine tick", "C:\\", 4).encode("utf-16")
        return 0, b""

    command = (PROGRAM, "--engine tick", "C:\\")
    assert engine.install_tasks(4, schtasks, command) == \
        (True, "Programado: cada hora, y la noche empieza a las 4:00 (despierta el equipo).")
    assert [call[:3] for call in calls] == [("/create", "/tn", engine.TASK), ("/create", "/tn", engine.NIGHT_TASK)]
    assert "PT1H" in files[0] and "T04:00:00" in files[1] and calls[0][-1] == "/f"
    calls.clear()
    assert engine.install_tasks(None, schtasks, command)[0]
    assert ("/delete", "/tn", engine.NIGHT_TASK, "/f") in calls  # Desktop's own night task, no longer needed
    refused = engine.install_tasks(None, lambda *arguments: (1, "Acceso denegado.".encode("utf-8")), command)
    assert refused == (False, f"Windows no dejó programar «{engine.TASK}»: Acceso denegado.")


# --- the memory page knows when the PC has gone quiet ------------------------------------------------------------------

def test_the_page_says_the_engine_is_not_working_when_the_pc_has_gone_quiet():
    now = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
    told = {"at": (now - timedelta(hours=5)).isoformat()}
    assert page._quiet_since(told, now) == told["at"]
    assert page._quiet_since({"at": (now - timedelta(minutes=50)).isoformat()}, now) is None
    assert page._quiet_since({"at": "nunca"}, now) is None and page._quiet_since(None, now) is None
    data = {}
    page.state(data)["report"] = {"status": "applied", "applied_version": 2, "declined_version": None, "reason": None,
                                  "mode": "local", "payment": "free", "frequency": "night", "authorized": True,
                                  "paused": False, "spent_today_eur": 0, "cap_today_eur": 0, "spent_month_eur": 0,
                                  "monthly_limit_eur": 0, "at": told["at"], "by": "INFINITO Motor cognitivo"}
    shown = page._status(page.TEXT["es"], data, now)
    assert "Tu PC no da señales desde el 01/12/2026 13:00" in shown and 'role="status"' in shown
    assert "no da señales" not in page._status(page.TEXT["es"], data, now - timedelta(hours=4))
