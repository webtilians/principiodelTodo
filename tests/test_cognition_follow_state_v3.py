"""What the engine follows outlives its reports: the state of each item is kept apart from the last MAX_REVIEWS."""
import json

import pytest

from src.infinito3 import remote_cognition as cognition

KEY = bytes(range(32))


@pytest.fixture
def folder(tmp_path):
    pytest.importorskip("cryptography")  # the engine's file is sealed
    return tmp_path / "accounts" / "ana"


def run(data, name, *items):
    return cognition.report(data, "Dot", {"run": name, "kind": "cycle", "follow_up": list(items)})


def change(folder, action):
    return cognition.change(folder, KEY, "ana", action)


def state(folder):
    return cognition.tracking(cognition.read(folder, KEY, "ana"))


def roll_over(data):
    """As many reports as are kept, none naming any item: every earlier report is cut."""
    for n in range(cognition.MAX_REVIEWS + 1):
        run(data, f"later-{n}")


def three(data):
    run(data, "one", {"id": "OPEN", "text": "Comparar dos noches.", "project": "Diario"},
        {"id": "DONE", "text": "Confirmar la build."}, {"id": "GONE", "text": "Mirar el desayuno."},
        {"id": "ASOC-CURSOR", "text": "Hasta dónde he asociado.", "note": "2026-12-01", "project": "INFINITO"})
    run(data, "two", {"id": "DONE", "status": "closed", "ids": ["m7"]},
        {"id": "GONE", "status": "dropped", "note": "Ya no importa."})


def test_items_outlive_the_reports_that_named_them(folder):
    change(folder, three)
    before, told = state(folder), cognition.follow_ups(cognition.read(folder, KEY, "ana"))
    change(folder, roll_over)
    data = cognition.read(folder, KEY, "ana")
    assert len(data["reviews"]) == cognition.MAX_REVIEWS and "one" not in [r["run"] for r in data["reviews"]]
    assert state(folder) == before
    assert json.loads(cognition.follow_ups(data))["follow_up"] == json.loads(told)["follow_up"]
    assert {k: v["status"] for k, v in before.items()} == {
        "OPEN": "open", "DONE": "closed", "GONE": "dropped", "ASOC-CURSOR": "open"}
    assert "[OPEN] Comparar dos noches." in cognition.summary(data, "https://x")
    assert "cited" not in cognition.follow_ups(data)


def test_a_file_from_before_is_migrated_once_and_forgets_nothing_it_still_had(folder):
    old = cognition._empty()
    three(old)
    expected = cognition.tracking(old)
    del old["tracked"], old["tracked_through"]
    cognition._write(folder, KEY, "ana", old)
    assert state(folder) == expected
    change(folder, cognition.mark_seen)
    change(folder, roll_over)
    assert state(folder) == expected


def test_reports_written_without_the_state_are_caught_up(folder):
    """A server rolled back to the code of before keeps adding reports and leaves the state as it was."""
    change(folder, three)
    data = cognition.read(folder, KEY, "ana")
    data["reviews"].append({**data["reviews"][-1], "id": "rollback", "run": "three", "follow_up": [
        {"id": "OPEN", "text": "Comparar dos noches.", "status": "closed", "ids": ["m9"], "note": "", "project": ""}]})
    cognition._write(folder, KEY, "ana", data)
    assert state(folder)["OPEN"]["status"] == "closed"


def test_forgetting_the_proof_of_a_close_does_not_reopen_it(folder):
    change(folder, lambda data: run(data, "one", {"id": "F", "text": "Algo de m1.", "ids": ["m1"]}))
    change(folder, lambda data: run(data, "two", {"id": "F", "status": "closed", "ids": ["m2"]}))
    change(folder, lambda data: cognition.drop_citing(data, ["m2"]))
    assert "F" not in state(folder)
    assert "Algo de m1." not in cognition.follow_ups(cognition.read(folder, KEY, "ana"))


def test_forgetting_where_an_item_came_from_takes_it_even_after_its_report_is_gone(folder):
    change(folder, lambda data: run(data, "one", {"id": "F", "text": "Algo de m1.", "ids": ["m1"]}))
    change(folder, lambda data: run(data, "two", {"id": "F", "status": "closed", "ids": ["m2"]}))
    change(folder, roll_over)
    change(folder, lambda data: cognition.drop_citing(data, ["m1"]))
    assert state(folder) == {}
    assert "Algo de m1.".encode() not in json.dumps(cognition.read(folder, KEY, "ana"), ensure_ascii=False).encode()


def test_an_update_keeps_what_it_does_not_say(folder):
    change(folder, three)
    change(folder, lambda data: run(data, "next", {"id": "DONE", "text": "Confirmar la build 11."},
                                    {"id": "GONE"}, {"id": "ASOC-CURSOR"}))
    now = state(folder)
    assert (now["DONE"]["status"], now["DONE"]["ids"]) == ("closed", ["m7"])
    assert (now["GONE"]["status"], now["GONE"]["note"]) == ("dropped", "Ya no importa.")
    assert (now["ASOC-CURSOR"]["status"], now["ASOC-CURSOR"]["note"]) == ("open", "2026-12-01")


def test_a_change_of_status_brings_its_own_proof(folder):
    change(folder, lambda data: run(data, "one", {"id": "F", "text": "Algo.", "ids": ["m1"], "note": "Nota."}))
    with pytest.raises(cognition.Refused, match="memories that show it done"):
        change(folder, lambda data: run(data, "two", {"id": "F", "status": "closed"}))
    change(folder, lambda data: run(data, "three", {"id": "F", "status": "closed", "ids": ["m2"]}))
    change(folder, lambda data: run(data, "four", {"id": "F", "status": "open"}))
    assert (state(folder)["F"]["status"], state(folder)["F"]["ids"], state(folder)["F"]["note"]) == ("open", [], "")


def test_open_items_are_never_cut_and_only_the_latest_done_stay(folder, monkeypatch):
    monkeypatch.setattr(cognition, "MAX_DONE", 1)
    change(folder, three)
    change(folder, lambda data: run(data, "next", {"id": "OPEN", "status": "dropped", "note": "Fin."}))
    assert set(state(folder)) == {"OPEN", "ASOC-CURSOR"}
