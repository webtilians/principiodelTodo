"""The cognitive engine's reviews on the person's page: kept sealed, read in full, decided only by the person."""
import json
import re

import pytest

from src.infinito3 import remote_apps, remote_cognition as cognition
from src.infinito3.remote_backup import MEMBER

KEY = bytes(range(32))


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "accounts" / "ana"


def review(run="r202611111735", **extra):
    return {"run": run, "summary": "Un día con avances.",
            "reflection": {"id": "b25bc042", "text": "Hoy veo un avance real.", "advice": "Comprobar antes de creer.",
                           "questions": ["¿Durará?"], "sources": ["m1", "m2"], "model": "gpt-6-astra"},
            "coverage": {"read": 39, "reported": 39, "nobody": 11, "limits": []},
            "audit": [{"role": "observer", "issue": "omission", "note": "Se le pasó.", "ids": ["m2"]}],
            "hypotheses": [{"id": "H1", "statement": "El arranque podría fallar.", "falsifier": "Una ejecución real.",
                            "verdict": "supported", "why": "Consta.", "ids": ["m1"]}],
            "costs": {"spent_eur": 0.477, "cap_eur": 1.0},
            "proposals": [{"id": "P1", "target_role": "observer", "guideline": "Separa decisión y ejecución.",
                           "rationale": "Las confunde.", "test": "Reprocesar."},
                          {"id": "P2", "target_role": "nobody", "guideline": "x"}],
            **extra}


def change(folder, action):
    return cognition.change(folder, KEY, "ana", action)


def test_a_review_is_kept_sealed_with_its_guidelines_waiting(folder):
    kept = change(folder, lambda data: cognition.report(data, "INFINITO Motor cognitivo", review()))
    assert kept["by"] == "INFINITO Motor cognitivo" and [p["id"] for p in kept["proposals"]] == ["P1"]
    assert b"avance" not in (folder / cognition.FILE).read_bytes()  # sealed
    data = cognition.read(folder, KEY, "ana")
    assert cognition.unseen(data) == 1 and cognition.waiting(data) == 1
    with pytest.raises(cognition.Refused, match="Already kept"):
        change(folder, lambda data: cognition.report(data, "x", review()))
    with pytest.raises(ValueError):
        cognition.read(folder, bytes(32), "ana")  # another key opens nothing


def test_a_secret_never_goes_in(folder):
    with pytest.raises(cognition.Refused, match="secret"):
        change(folder, lambda data: cognition.report(data, "x", review(summary="Mi contraseña es limonero-secreto-77")))
    assert not (folder / cognition.FILE).exists() or cognition.read(folder, KEY, "ana")["reviews"] == []


def test_only_the_person_decides_and_the_engine_reads_it(folder):
    change(folder, lambda data: cognition.report(data, "x", review()))
    assert change(folder, lambda data: cognition.decide(data, "P1", "approve", "Vale")) == "approved"
    with pytest.raises(cognition.Refused):
        change(folder, lambda data: cognition.decide(data, "P1", "reject"))  # already decided
    [decided] = json.loads(cognition.decisions(cognition.read(folder, KEY, "ana")))
    assert decided["status"] == "approved" and decided["note"] == "Vale"
    assert change(folder, lambda data: cognition.decide(data, "P1", "revoke")) == "revoked"
    # No tool decides: the engine's tools only keep a report and read decisions and what it follows.
    assert set(cognition.TOOL_DESCRIPTIONS) == {"cognition_report", "cognition_decisions", "cognition_follow_ups"}
    assert remote_apps.allowed("add", "cognition_report") and remote_apps.allowed("read", "cognition_decisions")
    assert remote_apps.allowed("read", "cognition_follow_ups") and not remote_apps.allowed("read", "cognition_report")


def test_forgetting_takes_what_cites_the_forgotten(folder):
    change(folder, lambda data: cognition.report(data, "x", review()))
    assert change(folder, lambda data: cognition.drop_citing(data, ["m2"])) == 2
    kept = cognition.read(folder, KEY, "ana")["reviews"][0]
    assert kept["audit"] == [] and kept["reflection"]["text"] == "" and len(kept["hypotheses"]) == 1


def test_the_notice_shows_until_read_and_while_a_guideline_waits(folder):
    t = cognition.TEXT["es"]
    change(folder, lambda data: cognition.report(data, "x", review()))
    data = cognition.read(folder, KEY, "ana")
    assert "dejó una revisión nueva" in cognition.notice(t, data) and "1 pauta" in cognition.notice(t, data)
    change(folder, cognition.mark_seen)
    assert "esperando tu decisión" in cognition.notice(t, cognition.read(folder, KEY, "ana"))
    change(folder, lambda data: cognition.decide(data, "P1", "reject"))
    assert cognition.notice(t, cognition.read(folder, KEY, "ana")) == ""


def test_its_file_goes_in_the_backups():
    assert MEMBER.fullmatch("accounts/ana/cognition.sealed")


# Dot as the engine (12/12/2026): one report per run, of a kind, with what it follows from one run to the next

def diary(run="dot-diary-2026-12-13", **extra):
    return {"run": run, "kind": "diary", "period": "2026-12-13", "summary": "Entrenó en bici; durmió 7 h 35 min.",
            "reflection": {"id": "5a345aaa", "text": "Día con cobertura parcial.", "sources": ["m1"]},
            "coverage": {"limits": ["Movimiento: subtotal del iPhone hasta las 22:44."]}, **extra}


def test_a_report_has_a_kind_and_a_period_and_says_nothing_it_did_not_say(folder):
    t = cognition.TEXT["es"]
    kept = change(folder, lambda data: cognition.report(data, "ChatGPT", diary(proposals=[
        {"id": "D1", "target_role": "engine", "guideline": "Comparar solo días comparables."}])))
    assert (kept["kind"], kept["period"], [p["id"] for p in kept["proposals"]]) == ("diary", "2026-12-13", ["D1"])
    for wrong, said in (({"kind": "novel"}, "kind is one of"), ({"period": "ayer"}, "period looks like")):
        with pytest.raises(cognition.Refused, match=said):
            change(folder, lambda data: cognition.report(data, "ChatGPT", diary(run="other", **wrong)))
    change(folder, lambda data: cognition.report(data, "ChatGPT", {"run": "dot-weekly-51", "kind": "weekly",
                                                                    "period": "2026-12-14/2026-12-20"}))
    page = cognition.body(t, cognition.read(folder, KEY, "ana"), "c", lambda **kw: "")
    assert "Diario del 13/12/2026" in page and "Revisión semanal del 14/12/2026 al 20/12/2026" in page
    assert "subtotal del iPhone" in page and "No dijo qué cubrió." in page and "para el <b>motor</b>" in page
    assert "Coste" not in page and "tuvo el día entero" not in page  # no cost or whole day it never claimed
    assert "<h3>Resumen</h3>" in page and "supervisor" not in page  # Dot has no supervisor


def test_a_follow_up_opens_changes_by_id_and_closes_only_with_proof(folder):
    change(folder, lambda data: cognition.report(data, "ChatGPT", diary(follow_up=[
        {"id": "F1", "text": "¿Se repite el desayuno en Manhattan?", "project": "Diario"},
        {"id": "F2", "text": "Confirmar si instaló la build 11."}])))
    for item, said in (({"id": "F1", "status": "closed"}, "memories that show it done"),
                       ({"id": "F2", "status": "dropped"}, "note saying why"),
                       ({"id": "F3"}, "needs its text"), ({"id": "F1", "status": "maybe"}, "status of follow-up")):
        with pytest.raises(cognition.Refused, match=said):
            change(folder, lambda data: cognition.report(data, "ChatGPT", diary(run="next", follow_up=[item])))
    change(folder, lambda data: cognition.report(data, "ChatGPT", diary(
        run="dot-diary-2026-12-14", period="2026-12-14",
        follow_up=[{"id": "F1", "status": "closed", "ids": ["m7", "m8"], "note": "Dos visitas en dos días."},
                   {"id": "F2", "status": "dropped", "note": "Ya no importa."}])))
    data = cognition.read(folder, KEY, "ana")
    state = cognition.tracking(data)
    assert state["F1"]["status"] == "closed" and state["F1"]["text"].startswith("¿Se repite")  # text carried on
    assert state["F1"]["project"] == "Diario" and state["F1"]["since"] == data["reviews"][0]["at"]
    told = json.loads(cognition.follow_ups(data))
    assert {i["id"] for i in told["follow_up"]} == {"F1", "F2"} and told["last"]["diary"]["run"] == "dot-diary-2026-12-14"
    page = cognition.body(cognition.TEXT["es"], data, "c", lambda **kw: "")
    assert "Nada abierto ahora." in page and "Cerrados y descartados (2)" in page and "2 prueba(s)" in page
    # Forgetting the proof of the close takes the close away: the item is open again, not proven done.
    change(folder, lambda data: cognition.drop_citing(data, ["m8"]))
    assert cognition.tracking(cognition.read(folder, KEY, "ana"))["F1"]["status"] == "open"


def test_the_briefing_says_what_waits_and_what_is_open(folder):
    assert cognition.summary(cognition.read(folder, KEY, "ana"), "https://x") == ""
    change(folder, lambda data: cognition.report(data, "ChatGPT", diary(follow_up=[
        {"id": "F1", "text": "Comparar el sueño de dos noches completas.", "project": "Diario"}])))
    data = cognition.read(folder, KEY, "ana")
    told = cognition.summary(data, "https://x")
    assert "1 report(s) the user has not read yet: diary 2026-12-13 by ChatGPT" in told
    assert "[F1] Comparar el sueño" in told and "https://x/memory?view=cognition" in told and "not facts" in told
    assert "[F1]" in cognition.summary(data, "https://x", "diario") and cognition.summary(data, "https://x", "Otro") == ""
    change(folder, cognition.mark_seen)
    assert "has not read" not in cognition.summary(cognition.read(folder, KEY, "ana"), "https://x")


def test_reviews_kept_before_kinds_read_as_the_pc_engines(folder):
    old = {"reviews": [{**cognition.report(cognition._empty(), "x", review()), "seen": False}]}
    for field in ("kind", "period", "follow_up"):
        del old["reviews"][0][field]
    del old["reviews"][0]["coverage"]["declared"]
    cognition._write(folder, KEY, "ana", old)
    [kept] = cognition.read(folder, KEY, "ana")["reviews"]
    assert (kept["kind"], kept["period"], kept["follow_up"], kept["coverage"]["declared"]) == ("review", "", [], True)
    page = cognition.body(cognition.TEXT["es"], cognition.read(folder, KEY, "ana"), "c", lambda **kw: "")
    assert "<b>Revisión</b>" in page and "Leyó 39 recuerdos nuevos" in page and "0.477" in page
    assert "Lo que te dice el supervisor" in page


# The whole way: the engine reports over MCP, the person reads and decides on the page, the engine reads it back

def test_the_engine_reports_and_the_person_decides_on_the_page(server):  # noqa: F811
    from tests.test_remote_accounts_v3 import app_session
    from tests.test_remote_memory_page_v3 import browser, csrf_of, enter

    base, _, _ = server
    steps = [("remember", {"statement": "Decidimos probar el motor cognitivo.", "kind": "decision"}),
             ("cognition_report", {"review": review()})]
    (_, kept), _, _ = app_session(base, steps, mode="signup", name="iris")
    assert kept.startswith("Kept as review") and "1 guideline(s) waiting" in kept
    with browser() as client:
        home = enter(client, base, "iris")
        assert "Tu motor cognitivo dejó una revisión nueva" in home.text and "view=cognition" in home.text
        page = client.get(f"{base}/memory", params={"view": "cognition"})
        for words in ("Un día con avances.", "Hoy veo un avance real.", "Se le pasó.", "El arranque podría fallar.",
                      "Separa decisión y ejecución.", "Aceptar", "Rechazar", "0.477"):
            assert words in page.text, words
        decided = client.post(f"{base}/memory", data={"action": "cognition_approve", "id": "P1", "text": "",
                                                      "csrf": csrf_of(page)})
        assert "Pauta aceptada" in decided.text and "Retirar" in decided.text
        assert "dejó una revisión nueva" not in client.get(f"{base}/memory").text  # read, and nothing waits
        forged = client.post(f"{base}/memory", data={"action": "cognition_revoke", "id": "P1", "csrf": "not-it"})
        assert forged.status_code == 403
    (decisions,), _, _ = app_session(base, [("cognition_decisions", {})], name="iris")
    assert json.loads(decisions)[0]["status"] == "approved"


def test_dot_reports_its_day_once_and_every_app_sees_what_is_open(server):  # noqa: F811
    from tests.test_remote_accounts_v3 import app_session
    from tests.test_remote_memory_page_v3 import browser, enter

    base, _, _ = server
    steps = [("remember", {"statement": "Entrené en bici en Pinillalinos.", "kind": "fact"}),
             ("cognition_report", {"review": diary(follow_up=[{"id": "F1", "text": "Comparar dos noches completas."}])}),
             ("cognition_report", {"review": diary()}),  # sent again when unsure it arrived: kept once
             ("cognition_follow_ups", {}), ("briefing", {})]
    (_, kept, again, followed, briefed), _, _ = app_session(base, steps, mode="signup", name="dora")
    assert kept.startswith("Kept as review") and again.startswith("Already kept")
    assert json.loads(followed)["follow_up"][0]["id"] == "F1"
    assert "[F1] Comparar dos noches completas." in briefed and "diary 2026-12-13" in briefed
    with browser() as client:
        assert "Tu motor cognitivo dejó una revisión nueva" in enter(client, base, "dora").text
        page = client.get(f"{base}/memory", params={"view": "cognition"})
        for words in ("Diario del 13/12/2026", "Seguimiento", "Comparar dos noches completas.", "Día con cobertura"):
            assert words in page.text, words


from tests.test_remote_accounts_v3 import server  # noqa: E402,F401  # the fixture
