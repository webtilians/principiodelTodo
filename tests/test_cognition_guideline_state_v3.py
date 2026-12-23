"""The engine's guidelines outlive its reports: what the person decided is kept apart from the last MAX_REVIEWS."""
import json

import pytest

from src.infinito3 import remote_cognition as cognition

KEY = bytes(range(32))


@pytest.fixture
def folder(tmp_path):
    pytest.importorskip("cryptography")  # the engine's file is sealed
    return tmp_path / "accounts" / "ana"


def run(data, name, *ids):
    proposals = [{"id": i, "target_role": "engine", "guideline": f"Pauta {i}."} for i in ids]
    return cognition.report(data, "Dot", {"run": name, "kind": "cycle", "proposals": proposals})


def change(folder, action):
    return cognition.change(folder, KEY, "ana", action)


def read(folder):
    return cognition.read(folder, KEY, "ana")


def told(folder):
    return {p["id"]: p["status"] for p in json.loads(cognition.decisions(read(folder)))}


def roll_over(data):
    for n in range(cognition.MAX_REVIEWS + 1):
        run(data, f"later-{n}")


def three(data):
    run(data, "one", "YES", "NO", "WAIT")
    cognition.decide(data, "YES", "approve", "Vale")
    cognition.decide(data, "NO", "reject")


def page(folder):
    return cognition.body(cognition.TEXT["es"], read(folder), "c", lambda **kw: f'<input value="{kw["id"]}">')


def test_guidelines_outlive_the_report_that_proposed_them(folder):
    change(folder, three)
    before = cognition.decisions(read(folder))
    change(folder, roll_over)
    assert "one" not in [r["run"] for r in read(folder)["reviews"]]
    assert cognition.decisions(read(folder)) == before
    assert cognition.waiting(read(folder)) == 1
    shown = page(folder)  # the person can still decide on them, and withdraw the accepted one
    assert "Pauta YES." in shown and "Pauta WAIT." in shown and "Pauta NO." not in shown
    assert 'value="YES"' in shown and 'value="WAIT"' in shown
    change(folder, lambda data: cognition.decide(data, "YES", "revoke"))
    change(folder, lambda data: cognition.decide(data, "WAIT", "approve"))
    assert told(folder) == {"YES": "revoked", "NO": "rejected", "WAIT": "approved"}


def test_a_guideline_is_shown_once_while_its_report_is_kept(folder):
    change(folder, three)
    assert page(folder).count("Pauta WAIT.") == 1


def test_an_id_stays_taken_after_its_report_is_gone(folder):
    change(folder, three)
    change(folder, roll_over)
    assert change(folder, lambda data: run(data, "again", "YES"))["proposals"] == []
    assert told(folder)["YES"] == "approved"


def test_a_file_from_before_is_migrated(folder):
    old = cognition._empty()
    three(old)
    del old["guidelines"]
    cognition._write(folder, KEY, "ana", old)
    change(folder, roll_over)
    assert told(folder) == {"YES": "approved", "NO": "rejected", "WAIT": "pending"}


def test_a_decision_made_by_the_code_of_before_is_taken(folder):
    """A server rolled back decides on the report's copy and leaves the state as it was."""
    change(folder, three)
    data = read(folder)
    data["reviews"][0]["proposals"][0].update(status="revoked", decided_at="2999-01-01T00:00:00+00:00")
    cognition._write(folder, KEY, "ana", data)
    assert told(folder)["YES"] == "revoked"


def test_waiting_and_accepted_are_never_cut_and_only_the_latest_done_stay(folder, monkeypatch):
    monkeypatch.setattr(cognition, "MAX_DONE", 0)
    change(folder, three)
    change(folder, roll_over)
    assert told(folder) == {"YES": "approved", "WAIT": "pending"}
