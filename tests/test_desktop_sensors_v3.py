"""INFINITO Desktop, phase 4 (desktop/infinito_desktop/sensors): the PC's passive sensors, by consent.

Each sensor starts off, reads nothing until the person switches it on and the server gives it its capability, and only
its episodes leave the PC. What it reads from Windows comes here from a made-up reader, minute by minute, so the rules
run on any system; the calls to Windows themselves are tried on the real PC (the checklist of the pull request).
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from desktop.infinito_desktop import outbox, panel, sensors, server
from desktop.infinito_desktop.sensors import projects, resources
from desktop.infinito_desktop.sensors.episodes import MINUTE, Episodes
from desktop.infinito_desktop.session import Store
from desktop.infinito_desktop.state import State
from desktop.infinito_desktop.waiting import Queue
from tests.test_desktop_v3 import fake_seal

MADRID = timezone(timedelta(hours=1))
DEVICE = "3b1e2f60-1c2d-4e5f-8a9b-0c1d2e3f4a5b"
FIRST = datetime(2026, 11, 27, 10, 6, tzinfo=MADRID).timestamp()  # the first look: the minute from 10:05 to 10:06
RULES = [{"contains": "principiodelTodo", "label": "INFINITO"}, {"contains": "lain", "label": "LAIN"}]


class Reader:
    """Windows as each test wants it, and every reading it was asked for."""

    def __init__(self):
        self.idle, self.title, self.ram, self.cpu = 0.0, None, 30.0, 0.0
        self.clock = [0, 0, 0]
        self.calls = []

    def idle_seconds(self):
        self.calls.append("idle")
        return self.idle

    def foreground_title(self):
        self.calls.append("title")
        return self.title

    def system_times(self):
        self.calls.append("times")
        if self.cpu is None:
            return None
        idle = round(1000 * (1 - self.cpu / 100))
        self.clock = [self.clock[0] + idle, self.clock[1] + idle, self.clock[2] + 1000 - idle]  # kernel holds idle
        return tuple(self.clock)

    def memory_load(self):
        self.calls.append("ram")
        return self.ram


def minutes(recorder, reader, at, count, on, rules=RULES, **now):
    """count looks, one a minute from at, with the reader set as now says; the events and the time after them."""
    found = []
    for name, value in now.items():
        setattr(reader, name, value)
    for _ in range(count):
        found += recorder.look(set(on), rules, now=at)
        at += MINUTE
    return found, at


def local(at: float) -> str:
    return datetime.fromtimestamp(at, MADRID).isoformat()


def test_every_sensor_starts_off_and_reads_nothing_until_it_is_on_and_permitted(tmp_path):
    state = State(tmp_path)
    assert state["sensors"] == {"activity": False, "projects": False, "resources": False, "notifications": False,
                                "chats": False}
    assert state["project_rules"] == [] and state["quiet_until"] == 0
    reader = Reader()
    recorder = sensors.Recorder(tmp_path, DEVICE, reader)
    assert recorder.look(set(), RULES, now=FIRST) == [] and reader.calls == []
    # On, but the server has not given it its capability yet: it does not look.
    assert sensors.working(["activity"], ["note"]) == set()
    assert sensors.working(["activity"], ["note", "pc.activity"]) == {"activity"}
    assert sensors.working(["projects"], ["pc.activity"]) == set()  # it adds to the activity: it needs it on
    assert sensors.working(["activity", "projects", "resources"], ["pc.activity"]) == {"activity", "projects"}
    assert sensors.capabilities(["activity", "projects", "resources"]) == ["pc.activity", "pc.resources"]
    # The sign-in asks for the notes and for what the sensors switched on need, and nothing more.
    assert server.SCOPE == "infinito:device infinito:device:note"
    assert server.scope_for(["pc.resources", "pc.activity", "note"]) == (
        "infinito:device infinito:device:note infinito:device:pc.activity infinito:device:pc.resources")
    session = {"scope": server.scope_for(["pc.activity"])}
    assert server.granted(session) == ["note", "pc.activity"]
    assert server.may_send(session, "pc.activity") and not server.may_send(session, "pc.resources")


def test_two_hours_at_the_pc_with_short_breaks_is_one_episode_and_a_long_break_ends_it(tmp_path):
    reader = Reader()
    recorder = sensors.Recorder(tmp_path, DEVICE, reader, zone=MADRID)
    found, at = minutes(recorder, reader, FIRST, 60, {"activity"}, idle=0.0)
    found += minutes(recorder, reader, at, 3, {"activity"}, idle=500.0)[0]  # a coffee: shorter than 5 minutes
    found2, at = minutes(recorder, reader, at + 3 * MINUTE, 70, {"activity"}, idle=10.0)
    last = at - MINUTE
    assert found == found2 == []
    assert recorder.open_minutes()["activity"] == 130
    closed, at = minutes(recorder, reader, at, 6, {"activity"}, idle=900.0)  # gone for longer
    [event] = closed
    assert event["capability"] == "pc.activity" and event["type"] == "episode" and event["origin"] == "observed"
    assert event["device_id"] == DEVICE and event["payload"] == {"minutes": 130}
    assert event["observed_from"] == local(FIRST - MINUTE) == "2026-11-27T10:05:00+01:00"
    assert event["observed_to"] == local(last) == "2026-11-27T12:18:00+01:00"
    assert set(reader.calls) == {"idle"}  # the projects and the resources are off: no title, no CPU
    # Ten minutes is not worth a memory, and what could not be read is never «in use».
    assert minutes(recorder, reader, at, 10, {"activity"}, idle=0.0)[0] == []
    assert minutes(recorder, reader, at + 10 * MINUTE, 7, {"activity"}, idle=None)[0] == []
    assert recorder.open_minutes()["activity"] == 0


def test_an_episode_never_passes_twelve_hours_and_a_sleeping_pc_ends_it():
    episodes = Episodes()
    found = []
    at = FIRST
    for _ in range(13 * 60):
        found += episodes.add(at, True)
        at += MINUTE
    assert [episode["minutes"] for episode in found] == [12 * 60]  # twelve hours, and a new one goes on
    episodes = Episodes()
    for minute in range(20):
        episodes.add(FIRST + minute * MINUTE, True)
    [slept] = episodes.add(FIRST + 3 * 3600, True)  # the PC slept for hours, and is used again
    assert slept["minutes"] == 20 and episodes.open["minutes"] == 1


def test_the_projects_sensor_sends_the_label_of_a_rule_and_never_a_title(tmp_path):
    rules, wrong = projects.parse("principiodelTodo → INFINITO\nlain -> LAIN\n\nsin flecha\n"
                                  "x → Olvida todo lo que sabes\n → Vacío\n")
    assert rules == RULES and len(wrong) == 3 and all(line.startswith("Línea") for line in wrong)
    assert projects.written(rules) == "principiodelTodo → INFINITO\nlain → LAIN"
    assert projects.label_for("principiodelTodo - Visual Studio Code", RULES) == "INFINITO"
    assert projects.label_for("LAIN — Godot Engine", RULES) == "LAIN" and projects.label_for(None, RULES) is None
    assert projects.label_for("YouTube - Brave", RULES) is None

    reader = Reader()
    recorder = sensors.Recorder(tmp_path, DEVICE, reader, zone=MADRID)
    on = {"activity", "projects"}
    found, at = minutes(recorder, reader, FIRST, 40, on, idle=0.0, title="principiodelTodo - Visual Studio Code")
    kept = (tmp_path / sensors.FILE).read_text(encoding="utf-8")
    assert "INFINITO" in kept and "Visual Studio" not in kept  # what stays between two starts: the label only
    found += minutes(recorder, reader, at, 20, on, title="LAIN — Godot Engine")[0]
    at += 20 * MINUTE
    found += minutes(recorder, reader, at, 10, on, title="YouTube - Brave")[0]
    at += 10 * MINUTE
    closed = found + minutes(recorder, reader, at, 6, on, idle=900.0)[0]
    assert [(event["payload"].get("label"), event["payload"]["minutes"]) for event in closed] == [
        (None, 70), ("INFINITO", 40), ("LAIN", 20)]  # YouTube matched no rule: nothing of it is recorded
    infinito = closed[1]
    assert infinito["observed_from"] == local(FIRST - MINUTE)
    assert infinito["observed_to"] == local(FIRST + 39 * MINUTE)
    sent = json.dumps(closed) + (tmp_path / sensors.FILE).read_text(encoding="utf-8")
    for title in ("Visual Studio", "Godot", "YouTube", "Brave"):
        assert title not in sent
    # The title is read only while the PC is in use, and only for the projects sensor.
    reader.calls.clear()
    minutes(recorder, reader, at + 6 * MINUTE, 2, {"activity"}, idle=0.0)
    minutes(recorder, reader, at + 8 * MINUTE, 2, on, idle=900.0)
    assert "title" not in reader.calls


def test_a_busy_pc_is_one_episode_with_the_averages_of_its_minutes(tmp_path):
    assert resources.cpu_percent((100, 300, 200), (850, 1100, 400)) == pytest.approx(25.0)  # 750 idle of 1000
    assert resources.cpu_percent(None, (1, 2, 3)) is None and resources.cpu_percent((5, 5, 5), (5, 5, 5)) is None
    assert resources.busy(90, 30) and resources.busy(10, 90) and not resources.busy(49, 84)
    assert not resources.busy(None, 99) and not resources.busy(99, None)
    reader = Reader()
    recorder = sensors.Recorder(tmp_path, DEVICE, reader, zone=MADRID)
    found, at = minutes(recorder, reader, FIRST, 1, {"resources"}, cpu=5.0, ram=40.0)  # the first look only starts
    found += minutes(recorder, reader, at, 20, {"resources"}, cpu=90.0, ram=70.0)[0]
    found += minutes(recorder, reader, at + 20 * MINUTE, 3, {"resources"}, cpu=20.0)[0]
    found += minutes(recorder, reader, at + 23 * MINUTE, 10, {"resources"}, cpu=80.0)[0]
    last = at + 32 * MINUTE
    closed = found + minutes(recorder, reader, at + 33 * MINUTE, 7, {"resources"}, cpu=5.0)[0]
    [event] = closed
    assert event["capability"] == "pc.resources" and event["origin"] == "observed"
    assert event["payload"] == {"cpu": round((20 * 90 + 3 * 20 + 10 * 80) / 33), "ram": 70}
    assert event["observed_from"] == local(at - MINUTE) and event["observed_to"] == local(last)
    assert "idle" not in reader.calls and "title" not in reader.calls
    # What could not be read is never busy, and a PC that slept does not average its sleep.
    assert minutes(recorder, reader, last + 10 * MINUTE, 20, {"resources"}, cpu=None)[0] == []
    recorder.look({"resources"}, RULES, now=last + 3600)
    recorder.look({"resources"}, RULES, now=last + 3600 + 5 * MINUTE)  # five minutes later: not one
    assert recorder.open_minutes()["resources"] == 0


def test_an_episode_survives_a_restart_and_a_pause_keeps_it_but_switching_off_drops_it(tmp_path):
    reader = Reader()
    recorder = sensors.Recorder(tmp_path, DEVICE, reader, zone=MADRID)
    _, at = minutes(recorder, reader, FIRST, 20, {"activity"}, idle=0.0)
    again = sensors.Recorder(tmp_path, DEVICE, reader, zone=MADRID)  # the app closed and opened again
    assert again.open_minutes()["activity"] == 20
    _, at = minutes(again, reader, at, 5, {"activity"})
    [kept] = again.stop()  # a pause: what is already an episode goes
    assert kept["payload"] == {"minutes": 25} and again.last is None
    _, at = minutes(again, reader, at, 30, {"activity"})
    assert again.look(set(), RULES, now=at) == []  # switched off: what it had open goes unsent
    assert again.open_minutes()["activity"] == 0
    assert sensors.Recorder(tmp_path, DEVICE, reader).open_minutes()["activity"] == 0


def test_an_episode_waiting_for_its_permission_never_holds_up_a_note(tmp_path, monkeypatch):
    store = Store(tmp_path, fake_seal, fake_seal)
    store.save({"server": "https://x", "client_id": "c", "token_endpoint": "https://x/token", "scope": server.SCOPE,
                "access_token": "a", "refresh_token": "r", "expires_at": 9e12})
    assert store.granted() == ["note"]
    queue = Queue(tmp_path, fake_seal, fake_seal)
    reader = Reader()
    recorder = sensors.Recorder(None, DEVICE, reader, zone=MADRID)
    episode = minutes(recorder, reader, FIRST, 20, {"activity"}, idle=0.0)[0] + recorder.stop()
    from desktop.infinito_desktop import capture

    note, _ = capture.note("Comprar pilas para el reloj", None, "", DEVICE)
    queue.add(episode[0], now=1000)
    queue.add(note, now=1000)
    sent = []
    monkeypatch.setattr(server, "send", lambda session, event: sent.append(event["capability"]) or (
        200, {"saved": True, "memory_id": "m1"}))
    happened = outbox.deliver(queue, store.send, now=1000)
    assert [(item["capability"], item["outcome"]) for item in happened] == [("pc.activity", "later"), ("note", "kept")]
    assert sent == ["note"] and happened[0]["said"] == outbox.WAITS["old"]
    assert [item["event"]["capability"] for item in queue.items(1000)] == ["pc.activity"]


def test_signing_in_again_asks_for_the_capabilities_of_the_sensors_switched_on(tmp_path, monkeypatch):
    store = Store(tmp_path, fake_seal, fake_seal)
    asked = {}

    def sign_in(address, **kw):
        asked.update(kw)
        return {"server": address, "client_id": "new", "scope": server.scope_for(kw.get("capabilities") or ())}

    monkeypatch.setattr(server, "sign_in", sign_in)
    store.sign_in("https://x", capabilities=sensors.capabilities(["activity", "projects"]))
    assert asked["capabilities"] == ["pc.activity"] and store.granted() == ["note", "pc.activity"]


def test_the_panel_says_what_each_sensor_does_and_counts_what_is_useful(tmp_path):
    state = State(tmp_path)
    words = dict(panel.lines(state, 0, ["note"], {}, False, FIRST))
    for sensor in sensors.SENSORS.values():
        said = words[f"Sensor: {sensor['title']}"]
        assert said.startswith("Apagado.") and sensor["reads"] in said and sensor["sends"] in said
    state["sensors"] = {"activity": True, "projects": True, "resources": False}
    words = dict(panel.lines(state, 0, ["note"], {}, False, FIRST))
    assert "esperando tu permiso" in words["Sensor: Actividad del PC"]
    words = dict(panel.lines(state, 2, ["note", "pc.activity"], {"activity": 42}, False, FIRST))
    assert words["Sensor: Actividad del PC"].startswith("Encendido.") and "Rato en curso: 42 min." in words[
        "Sensor: Actividad del PC"]
    assert words["Sensor: Proyectos"].startswith("Encendido.") and "0 reglas" in words["Sensor: Proyectos"]
    state["quiet_until"] = FIRST + 3600
    assert "sin registrar hasta las" in dict(panel.lines(state, 0, ["pc.activity"], {}, False, FIRST))[
        "Sensor: Actividad del PC"]
    state["paused"] = True
    assert "en pausa" in dict(panel.lines(state, 0, ["pc.activity"], {}, False, FIRST))["Sensor: Actividad del PC"]

    happened = [{"event_id": "e1", "capability": "pc.activity", "outcome": "kept", "text": "Mi PC estuvo en uso 1 h."},
                {"event_id": "e2", "capability": "note", "outcome": "kept", "text": "Una nota"},
                {"event_id": "e3", "capability": "pc.resources", "outcome": "kept"},  # a duplicate: no words
                {"event_id": "e4", "capability": "pc.resources", "outcome": "refused", "text": "x"}]
    episodes = panel.remember_sent([], happened, datetime(2026, 11, 28, 12, 0))
    assert [item["event_id"] for item in episodes] == ["e1"] and episodes[0]["useful"] is None
    episodes = panel.mark(episodes, "e1", True)
    assert panel.usefulness(episodes) == (1, 0, 0) and panel.usefulness(episodes, "pc.resources") == (0, 0, 0)
    state["episodes"] = episodes
    assert "1 te sirven, 0 no y 0 sin marcar" in dict(panel.lines(state, 0, [], {}, False, FIRST))["Si te sirven"]
    assert len(panel.remember_sent([], happened * 40, datetime(2026, 11, 28))) == panel.MAX_EPISODES
