"""RPG-UX-001. The numbers are the checks of docs/INFINITO_ROLEPLAY_RPG_UX_001_PROTOCOL.md."""
import json
import re

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("starlette")

from src.infinito3 import remote_roleplay_play as play  # noqa: E402
from src.infinito3.remote_roleplay import Refused  # noqa: E402
from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter  # noqa: E402
from tests.test_remote_roleplay_tactical_v3 import table  # noqa: E402
from tests.test_remote_roleplay_v3 import live  # noqa: E402,F401


def ask(rid="r1", who="Aldo", **more):
    return dict(id=rid, character=who, label="Sigilo", **more)


def fixed(*values):
    rolls = iter(values)
    return lambda sides: next(rolls)


def game(tmp_path):
    host, friend = table(tmp_path), table(tmp_path, "friend")
    rid = host.create("G", "Any", {"Aldo": "one", "Berta": "two"}, "Start")
    host.assign(rid, "Aldo")
    friend.join(host.assign(rid, "Berta", True))
    return host, friend, rid


def test_01_dice_open_ended_modifiers_and_bands():
    spec = play.request(ask(open="both", modifiers=[{"label": "Habilidad", "value": 55},
                                                    {"label": "Noche", "value": 20}],
                            bands=[{"min": 101, "label": "éxito"}, {"max": 100, "label": "a medias"}],
                            natural=[{"max": 2, "label": "pifia"}]), ["Aldo"])
    plain = play.roll(spec, fixed(71))
    assert (plain["total"], plain["outcome"], plain["dice"]) == (146, "éxito", [71])
    high = play.roll(spec, fixed(97, 99, 10))
    assert (high["natural_total"], high["dice"]) == (206, [97, 99, 10])
    low = play.roll(spec, fixed(4, 98, 20))
    assert low["natural_total"] == 4 - 98 - 20 and low["outcome"] == "a medias"
    assert play.roll(spec, fixed(2, 30))["outcome"] == "pifia"
    closed = play.request(ask(die=6, count=3), ["Aldo"])
    assert all(3 <= play.roll(closed)["total"] <= 18 for _ in range(200))
    for bad in (ask(die=6, open="high"), ask(who="Nadie"), ask(total=200), ask(modifiers=[{"value": 1}])):
        with pytest.raises(Refused):
            play.request(bad, ["Aldo"])


def test_02_03_04_06_a_roll_is_made_once_by_its_player_and_blocks_the_turn(tmp_path):
    host, friend, rid = game(tmp_path)
    host.submit(rid, 1, "Aldo", "a")
    friend.submit(rid, 1, "Berta", "b")
    with pytest.raises(Refused):
        friend.request_rolls(rid, 1, [ask()])
    host.request_rolls(rid, 1, [ask(), ask("r2", "Berta")])
    with pytest.raises(Refused, match="tiradas"):
        host.resolve(rid, 1, "Next")
    for who, roll_id, tool in ((host, "r2", False), (host, "r2", True), (friend, "r1", False)):
        with pytest.raises(Refused):
            who.roll(rid, roll_id, tool=tool)
    first = host.roll(rid, "r1", tool=True)
    assert host.roll(rid, "r1")["dice"] == first["dice"]
    assert host.request_rolls(rid, 1, [ask(modifiers=[{"label": "x", "value": 99}])])[0] == first
    with pytest.raises(Refused):
        host.roll(rid, "r1", cancel=True)
    host.request_rolls(rid, 1, [ask("r3", "Berta")])
    host.roll(rid, "r3", cancel=True)
    friend.roll(rid, "r2")
    assert host.resolve(rid, 1, "Next")["turn"] == 2
    with pytest.raises(Refused):
        host.roll(rid, "r1")  # it belongs to the closed turn


def test_05_08_each_sees_their_rolls_and_only_the_master_the_protocol(tmp_path):
    host, friend, rid = game(tmp_path)
    host.request_rolls(rid, 1, [ask("mine"), ask("theirs", "Berta"), ask("hidden", ""),
                                ask("shown", "", public=True)])
    assert [x["id"] for x in friend.view(rid)["rolls"]] == ["theirs", "shown"]
    assert [x["id"] for x in host.view(rid)["rolls"]] == ["mine", "shown"]
    master = host.view(rid, master=True)
    assert len(master["rolls"]) == 4 and master["protocol_version"] == 1 and "rp_roll_request" in master["protocol"]
    assert "protocol" not in friend.view(rid)


def test_07_10_bad_input_changes_nothing_and_old_rooms_stay(tmp_path):
    host, friend, rid = game(tmp_path)
    before = host.view(rid, master=True)
    assert before["rolls"] == [] and before["frame"] == {} and before["rules"] == []
    host.submit(rid, 1, "Aldo", "a")
    friend.submit(rid, 1, "Berta", "b")
    before = host.view(rid, master=True)
    with pytest.raises(Refused):
        host.request_rolls(rid, 1, [ask(), ask("r2", "Nadie")])
    for bad in (dict(frame={"html": "x"}), dict(frame={"options": ["a"] * 6}), dict(rules=[{"kind": "x", "text": "y"}]),
                dict(frame={"vitals": [{"name": "a", "hp": 1, "hp_max": 0}]})):
        with pytest.raises(Refused):
            host.resolve(rid, 1, "Next", **bad)
    assert host.view(rid, master=True) == before
    host.resolve(rid, 1, "Next", rules=[{"kind": "agreed", "text": "Sin dobles críticos"}])
    assert friend.view(rid)["rules"][0]["kind"] == "agreed"
    host.delete(rid)
    with pytest.raises(Refused):
        host.view(rid)


def test_09_11_through_the_tools_and_two_pages(live):
    host_url, guest_url = live + "/memory/roleplay", live + "/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    with browser() as gm, browser() as friend:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host_url))
        made = gm.post(host_url, data=dict(csrf=csrf, op="create", title="Juramento", system="MERP", turn=1,
                                           scene="Noche", name=["Aldo", "Berta"], sheet=["uno", "dos"]))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        owner = dict(csrf=csrf, rid=rid)
        gm.post(host_url, data=dict(owner, op="claim", seat="Aldo")).raise_for_status()
        invite = gm.post(host_url, data=dict(owner, op="invite", seat="Berta")).text
        other = dict(csrf=csrf_of(friend.get(guest_url)), rid=rid)
        code = re.search(r'id="code">[^<]*<p>([^<]+)', invite).group(1)
        friend.post(guest_url, data=dict(other, op="join", code=code)).raise_for_status()
        gm.post(host_url, data=dict(owner, op="submit", turn=1, seat="Aldo", action="vigilo")).raise_for_status()
        friend.post(guest_url, data=dict(other, op="submit", turn=1, seat="Berta", action="espero")
                    ).raise_for_status()
        (asked,), _, _ = app_session(live, [("rp_roll_request", dict(room_id=rid, turn=1, rolls=[
            ask("sneak", "Berta", modifiers=[{"label": "Noche", "value": 20}]), ask("secret", "Aldo")]))])
        assert len(json.loads(asked)["untrusted_game_data"]) == 2, asked
        page = friend.get(guest_url, params={"id": rid}).text
        assert "Te toca tirar" in page and "Noche +20" in page and "secret" not in page
        assert friend.get(guest_url, params={"id": rid, "status": 1}).json()["rolls"] == "1:sneak:0"
        friend.post(guest_url, data=dict(other, op="roll", seat="sneak")).raise_for_status()
        assert friend.post(guest_url, data=dict(other, op="roll", seat="secret")).status_code == 409
        (rolled, early), _, _ = app_session(live, [
            ("rp_roll", dict(room_id=rid, roll_id="secret")),
            ("rp_get_context", dict(room_id=rid))])
        assert "total" in json.loads(rolled)["untrusted_game_data"]
        assert all("dice" in x for x in json.loads(early)["untrusted_game_data"]["rolls"])
        frame = dict(clock="19 de octubre de 1640 · 20:51", dialogue=[{"who": "Berta", "line": "<script>x"}],
                     options=['Preparar una "emboscada"'], vitals=[{"name": "Aldo", "hp": 5, "hp_max": 35}],
                     objectives=["Reconocer la fortaleza"])
        (done,), _, _ = app_session(live, [("rp_resolve_turn", dict(room_id=rid, turn=1, scene="Sigue",
                                                                    frame=frame))])
        assert json.loads(done)["untrusted_game_data"]["turn"] == 2, done
        page = friend.get(guest_url, params={"id": rid}).text
        assert "20:51" in page and "5/35 PV" in page and "Reconocer la fortaleza" in page
        assert "<script>x" not in page and "&lt;script&gt;x" in page
        assert 'data-say="Preparar una &quot;emboscada&quot;"' in page


def test_the_running_game_is_one_screen_and_the_rest_opens_in_windows(live):
    host_url = live + "/memory/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    with browser() as gm:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host_url))
        made = gm.post(host_url, data=dict(csrf=csrf, op="create", title="Vista", system="MERP", turn=1,
                                           scene="La niebla cae.", name=["Aldo"], sheet=["uno"]))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        page = gm.post(host_url, data=dict(csrf=csrf, rid=rid, op="claim", seat="Aldo")).text
        assert '<div class="play" data-state="1"' in page
        assert page.index("La niebla cae.") < page.index('name="action"') < page.index('<dialog id="dlg-dados"')
        for key in ("dlg-jugadores", "dlg-chat", "dlg-historial", "dlg-mesa"):
            assert f'data-open="{key}"' in page and f'<dialog id="{key}"' in page
        assert page.index('<dialog id="dlg-chat"') < page.index('id="talk"')
        assert page.index('<dialog id="dlg-mesa"') < page.index('value="delete"')
        gm.post(host_url, data=dict(csrf=csrf, rid=rid, op="submit", turn=1, seat="Aldo", action="vigilo")
                ).raise_for_status()
        page = gm.get(host_url, params={"id": rid}).text
        assert '<dialog id="dlg-master"' in page and "Confirmado" in page
