"""INFINITO Desktop, phase 5, part A of M3 (desktop/infinito_desktop/planner.py): lending the PC to a local model while
the person is away, and giving it back the moment they return.

What Windows says comes here from a made-up reader and a made-up clock, so every rule of the protocol runs on any
system: each condition that opens the window, each that closes it, what is read and when, and what is published for
the worker (cognition/local.py). The calls to Windows themselves are tried on the real PC.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from cognition import local
from desktop.infinito_desktop import planner
from desktop.infinito_desktop.planner import Planner

MADRID = timezone(timedelta(hours=1))
NIGHT = datetime(2026, 12, 1, 2, 0, tzinfo=MADRID)
ON = {"lend": True, "paused": False, "quiet": False, "hours": None}


class Reader:
    """A PC that is plugged in, unused for an hour, quiet and cool, unless a test says otherwise."""

    def __init__(self):
        self.idle, self.ram, self.cpu, self.plugged, self.card = 3600.0, 40.0, 5.0, True, 55.0
        self.times = [0, 0, 0]
        self.calls = []

    def idle_seconds(self):
        self.calls.append("idle")
        return self.idle

    def memory_load(self):
        self.calls.append("ram")
        return self.ram

    def plugged_in(self):
        self.calls.append("plugged")
        return self.plugged

    def system_times(self):
        """A minute of CPU at self.cpu percent: kernel time includes idle time, as Windows gives them."""
        self.calls.append("cpu")
        if self.cpu is None:
            return None
        self.times = [self.times[0] + int(1000 * (1 - self.cpu / 100)), self.times[1] + 1000, self.times[2]]
        return tuple(self.times)

    def gpu(self):
        self.calls.append("gpu")
        return None if self.card is None else (self.card, 0.0, 9.0)


class Clock:
    def __init__(self, start=NIGHT):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def pc(tmp_path):
    reader, clock = Reader(), Clock()
    return Planner(tmp_path, reader, clock), reader, clock, tmp_path


def ask(folder, clock):
    local.want(folder, "test", clock())


def published(folder):
    return json.loads((folder / planner.FILE).read_text(encoding="utf-8"))


def open_it(lender, reader, clock, folder, settings=ON):
    """Work waits; three looks a minute apart: the first starts the CPU's count, the next two give its figures."""
    ask(folder, clock)
    for _ in range(2):
        lender.look(settings)
        clock.advance(60)
    return lender.look(settings)


def test_switched_off_it_reads_nothing_and_says_so(pc):
    lender, reader, clock, folder = pc
    ask(folder, clock)
    said = lender.look({**ON, "lend": False})
    assert reader.calls == [] and said["open"] is False and published(folder)["reason"] == "Apagado."


def test_switched_on_it_reads_nothing_until_some_work_waits(pc):
    lender, reader, clock, folder = pc
    said = lender.look(ON)
    assert reader.calls == [] and said["reason"] == "Sin trabajo esperando."
    ask(folder, clock)
    lender.look(ON)
    assert "idle" in reader.calls


def test_it_opens_with_everything_free_and_publishes_a_short_lease(pc):
    lender, reader, clock, folder = pc
    ask(folder, clock)
    for _ in range(2):
        said = lender.look(ON)
        assert said["open"] is False and "CPU" in said["reason"]  # the CPU needs two figures, a minute each
        clock.advance(60)
    assert "gpu" not in reader.calls  # the card is read only when it alone decides
    said = lender.look(ON)
    assert said["open"] is True and said["reason"] == planner.FREE
    assert datetime.fromisoformat(said["lease_until"]) == clock() + timedelta(seconds=planner.LEASE_SECONDS)
    assert said == published(folder) and said["version"] == 1
    assert said["limits"] == {"ram": 90, "gpu_temp": 83} and said["load"] == {"cpu": 5, "ram": 40, "gpu_temp": 55}
    assert local.window(folder, clock())[0] is True
    clock.advance(planner.LEASE_SECONDS)
    assert local.window(folder, clock()) == (False, "La ventana caducó: INFINITO Desktop no la ha renovado.")


@pytest.mark.parametrize("change, reason", [
    ({"plugged": False}, "Con batería: nunca trabaja así."),
    ({"plugged": None}, "No sé si el PC está enchufado."),
    ({"idle": 599.0}, "Esperando a que no uses el PC durante 10 minutos."),
    ({"idle": None}, "No sé si estás usando el PC."),
    ({"cpu": 25.0}, "La CPU está ocupada, o aún no la he mirado dos veces."),
    ({"cpu": None}, "La CPU está ocupada, o aún no la he mirado dos veces."),
    ({"ram": 80.0}, "La RAM está ocupada."),
    ({"ram": None}, "No sé cuánta RAM queda."),
    ({"card": 75.0}, "La gráfica está a 75 °C."),
    ({"card": None}, "No sé la temperatura de la gráfica."),
])
def test_each_condition_alone_keeps_it_closed(pc, change, reason):
    lender, reader, clock, folder = pc
    for name, value in change.items():
        setattr(reader, name, value)
    said = open_it(lender, reader, clock, folder)
    assert said["open"] is False and said["reason"] == reason
    assert local.window(folder, clock()) == (False, reason)


@pytest.mark.parametrize("settings, reason", [
    ({**ON, "paused": True}, "En pausa."),
    ({**ON, "quiet": True}, "Sin registrar durante una hora."),
    ({**ON, "hours": [8, 20]}, "Fuera de las horas permitidas (de 08:00 a 20:00)."),
])
def test_the_pauses_and_the_hours_keep_it_closed_without_reading(pc, settings, reason):
    lender, reader, clock, folder = pc
    said = open_it(lender, reader, clock, folder, settings)
    assert said["reason"] == reason and reader.calls == []


def test_the_hours_may_cross_midnight():
    assert planner.within([22, 7], NIGHT) and planner.within([22, 7], NIGHT.replace(hour=23))
    assert not planner.within([22, 7], NIGHT.replace(hour=12)) and planner.within(None, NIGHT)
    assert planner.within([5, 5], NIGHT) and planner.hours_said(None) == "a cualquier hora"


def test_the_person_coming_back_closes_it_and_says_when(pc):
    lender, reader, clock, folder = pc
    assert open_it(lender, reader, clock, folder)["open"] is True
    assert lender.next_look() == planner.OPEN_EVERY
    clock.advance(2)
    reader.idle = 1.5
    said = lender.look(ON)
    assert said["open"] is False and said["reason"] == "Estás usando el PC."
    assert datetime.fromisoformat(said["returned_at"]) == (clock() - timedelta(seconds=1.5)).replace(microsecond=0)
    assert lender.next_look() == planner.CLOSED_EVERY and local.window(folder, clock())[0] is False


@pytest.mark.parametrize("change, reason", [
    ({"plugged": False}, "Con batería: nunca trabaja así."),
    ({"ram": 90.0}, "La RAM está casi llena."),
    ({"card": 83.0}, "La gráfica está a 83 °C."),
])
def test_while_open_each_limit_closes_it(pc, change, reason):
    lender, reader, clock, folder = pc
    assert open_it(lender, reader, clock, folder)["open"] is True
    for name, value in change.items():
        setattr(reader, name, value)
    clock.advance(planner.GPU_EVERY)
    assert lender.look(ON)["reason"] == reason


def test_while_open_it_stays_open_between_the_two_limits_and_the_cpu_does_not_close_it(pc):
    lender, reader, clock, folder = pc
    assert open_it(lender, reader, clock, folder)["open"] is True
    reader.card, reader.ram, reader.cpu, reader.idle = 80.0, 85.0, 100.0, 4000.0  # the work's own load
    clock.advance(planner.GPU_EVERY)
    assert lender.look(ON)["open"] is True


def test_while_open_the_card_is_read_every_ten_seconds_and_a_failed_reading_closes_it(pc):
    lender, reader, clock, folder = pc
    open_it(lender, reader, clock, folder)
    reader.calls.clear()
    for _ in range(4):  # 8 seconds, a look every 2
        clock.advance(planner.OPEN_EVERY)
        lender.look(ON)
    assert reader.calls.count("gpu") == 0 and "cpu" not in reader.calls
    clock.advance(planner.OPEN_EVERY)
    lender.look(ON)
    assert reader.calls.count("gpu") == 1
    reader.card = None
    clock.advance(planner.GPU_EVERY)
    assert lender.look(ON)["reason"] == "No sé la temperatura de la gráfica."


def test_after_closing_it_needs_two_new_looks_of_the_cpu(pc):
    lender, reader, clock, folder = pc
    open_it(lender, reader, clock, folder)
    reader.idle = 0.5
    clock.advance(2)
    lender.look(ON)
    reader.idle = 3600.0
    for _ in range(2):
        clock.advance(60)
        assert "CPU" in lender.look(ON)["reason"]
    clock.advance(60)
    assert lender.look(ON)["open"] is True


def test_a_request_for_the_window_lasts_a_quarter_of_an_hour(tmp_path):
    local.want(tmp_path, "m3", NIGHT)
    assert planner.wanted(tmp_path, NIGHT + timedelta(seconds=planner.WANTED_FOR - 1))
    assert not planner.wanted(tmp_path, NIGHT + timedelta(seconds=planner.WANTED_FOR))
    local.done_wanting(tmp_path)
    assert not planner.wanted(tmp_path, NIGHT)
    (tmp_path / planner.WANTED).write_text("{broken", encoding="utf-8")
    assert not planner.wanted(tmp_path, NIGHT)


def test_switching_it_off_closes_an_open_window_at_once(pc):
    lender, reader, clock, folder = pc
    open_it(lender, reader, clock, folder)
    clock.advance(1)
    assert lender.look({**ON, "lend": False})["reason"] == "Apagado."
    assert local.window(folder, clock()) == (False, "Apagado.")


def test_a_closed_window_that_does_not_change_is_not_written_again(pc):
    lender, reader, clock, folder = pc
    lender.look(ON)
    path = folder / planner.FILE
    first = path.read_text(encoding="utf-8")
    clock.advance(60)
    lender.look(ON)
    assert path.read_text(encoding="utf-8") == first


def test_the_hours_written_in_settings_are_read_or_refused():
    assert planner.read_hours("", "") == (None, None)
    assert planner.read_hours(" 22 ", "7") == ([22, 7], None)
    assert planner.read_hours("22", "")[1] == "Pon las dos horas, o deja las dos vacías para cualquier hora."
    assert planner.read_hours("25", "7")[1] == "Las horas van de 0 a 23."
    assert planner.read_hours("diez", "7")[1] == "Las horas van de 0 a 23."


def test_the_panel_says_whether_the_pc_is_lent_what_it_reads_and_that_it_sends_nothing(tmp_path):
    from desktop.infinito_desktop import panel
    from desktop.infinito_desktop.state import State

    state = State(tmp_path)
    off = dict(panel.lines(state, 0, [], {}, False, NIGHT.timestamp()))["Prestar el PC"]
    assert off.startswith("Apagado.") and "No envía nada." in off and "temperatura de la gráfica" in off
    state["lend"], state["lend_hours"] = True, [22, 7]
    on = dict(panel.lines(state, 0, [], {}, False, NIGHT.timestamp(), planner.FREE))["Prestar el PC"]
    assert on.startswith("Encendido, de 22:00 a 07:00 y nunca con batería. Ahora: Libre: el PC está prestado.")


def test_a_moment_of_windows_refusing_the_file_is_tried_again(pc, monkeypatch):
    """Windows refuses to replace or read a file another process has open for that instant: both sides try again."""
    from pathlib import Path

    lender, reader, clock, folder = pc
    real_replace, real_read = Path.replace, Path.read_text
    refusals = {"replace": 2, "read": 2}

    def replace(self, target):
        if refusals["replace"]:
            refusals["replace"] -= 1
            raise PermissionError("in use")
        return real_replace(self, target)

    def read_text(self, *args, **kwargs):
        if self.name == planner.FILE and refusals["read"]:
            refusals["read"] -= 1
            raise PermissionError("in use")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(Path, "read_text", read_text)
    said = open_it(lender, reader, clock, folder)
    assert said["open"] is True and refusals == {"replace": 0, "read": 2}
    assert local.window(folder, clock())[0] is True and refusals["read"] == 0
