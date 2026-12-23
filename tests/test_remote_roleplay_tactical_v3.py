"""Tactical Engine v1. The numbers in the test names are the checks of
docs/INFINITO_TACTICAL_ENGINE_V1_PROTOCOL.md. The fortress is an invented fixture, not a published map."""
import json
import re
import secrets
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("starlette")

from src.infinito3 import remote_backup  # noqa: E402
from src.infinito3 import remote_roleplay_map as tactical  # noqa: E402
from src.infinito3 import remote_roleplay_map_svg as drawing  # noqa: E402
from src.infinito3.remote_accounts import Accounts, Grants  # noqa: E402
from src.infinito3.remote_roleplay import Refused, Table  # noqa: E402
from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter  # noqa: E402
from tests.test_remote_roleplay_v3 import live  # noqa: E402,F401


def zone(iid, name, x, y, w, h):
    return {"op": "add", "item": dict(id=iid, type="zone", name=name, x=x, y=y, w=w, h=h)}


def thing(iid, shape, x, y, **more):
    return {"op": "add", "item": dict(id=iid, type=shape, x=x, y=y, **more)}


def fortress(one="Aldo", two="Berta"):
    return [
        zone("guard", "Sala de guardia", 1, 1, 6, 5),
        zone("cells", "Mazmorras", 9, 1, 8, 5),
        zone("store", "Almacén", 1, 8, 5, 4),
        thing("stairs", "stairs", 7, 2, w=2, h=2, name="Escaleras"),
        thing("drain", "passage", 0, 0, points=[[13, 6], [13, 11], [18, 11]], name="Pasadizo del desagüe",
              hidden=True),
        thing("bars", "door", 9, 2, w=0.3, h=2, name="Reja", state="closed", zone="cells"),
        thing("wall", "wall", 0, 0, points=[[8, 1], [8, 6]]),
        thing("pit", "trap", 4, 4, name="Foso oculto", hidden=True, zone="guard", note="SECRET-TRAP-NOTE"),
        thing("one", "entity", 2, 3, kind="pc", character=one, name=one, hp=30, hp_max=30),
        thing("two", "entity", 3, 3, kind="pc", character=two, name=two, hp=25, hp_max=25),
        thing("warden", "entity", 5, 2, kind="enemy", name="Carcelero", hp=40, hp_max=40),
        thing("prisoner", "entity", 12, 3, kind="npc", name="SECRET-PRISONER", zone="cells"),
        thing("captain", "entity", 2, 10, kind="enemy", name="SECRET-CAPTAIN", zone="store"),
    ]


def reveal(*ids, to=None):
    return dict(op="reveal", ids=list(ids), **({"to": to} if to else {}))


def table(tmp_path, person="owner", key=None):
    return Table(Accounts(tmp_path), Grants(tmp_path), person, key or secrets.token_bytes(32))


def game(tmp_path):
    host = table(tmp_path)
    friend = table(tmp_path, "friend")
    rid = host.create("Rescue", "Any system", {"Aldo": "one", "Berta": "two"}, "Start")
    host.assign(rid, "Aldo")
    friend.join(host.assign(rid, "Berta", True))
    host.create_map(rid, "fort", "Fortaleza", 20, 13, fortress())
    return host, friend, rid


def ids(seen):
    return {i["id"] for i in seen["items"]}


def seen_by(who, rid, **more):
    return who.map(rid, "fort", **more)[0]


def test_01_02_persists_and_draws_the_same_bytes(tmp_path):
    key = secrets.token_bytes(32)
    host = table(tmp_path, key=key)
    rid = host.create("G", "S", {"Aldo": "one", "Berta": "two"}, "Start")
    host.create_map(rid, "fort", "Fortaleza", 20, 13, fortress() + [reveal("guard", "warden")])
    again = table(tmp_path, key=key)
    first, second = seen_by(host, rid, master=True), seen_by(again, rid, master=True)
    assert first == second and first["version"] == 1
    assert drawing.svg(first) == drawing.svg(second)


def test_03_04_a_player_gets_only_what_their_character_has_seen(tmp_path):
    host, friend, rid = game(tmp_path)
    assert ids(seen_by(friend, rid)) == {"two"}  # their own token, nothing else
    host.update_map(rid, "fort", 1, [reveal("guard", "warden", "one", "two")], "a")
    host.update_map(rid, "fort", 2, [reveal("cells", "stairs", to=["Aldo"])], "b")
    theirs, mine = seen_by(friend, rid), seen_by(host, rid)
    assert ids(theirs) == {"guard", "warden", "one", "two"}
    assert {"cells", "stairs", "bars"} <= ids(mine) and "prisoner" not in ids(mine) and "pit" not in ids(mine)
    out = json.dumps(theirs, ensure_ascii=False) + drawing.svg(theirs)
    for secret in ("SECRET", "Mazmorras", "Reja", "Foso", "Almacén", "note", "hidden"):
        assert secret not in out, secret
    hurt = {i["id"]: i for i in theirs["items"]}
    assert hurt["two"]["hp"] == 25 and "hp" not in hurt["one"] and "hp" not in hurt["warden"]


def test_05_11_a_lost_enemy_stays_where_it_was_seen_and_history_rebuilds(tmp_path):
    host, friend, rid = game(tmp_path)
    host.update_map(rid, "fort", 1, [reveal("guard", "warden", "one", "two")], "a")
    host.update_map(rid, "fort", 2, [dict(op="conceal", ids=["warden"], **{"from": ["Berta"]})], "b")
    host.update_map(rid, "fort", 3, [dict(op="move", id="warden", to=[6, 4])], "c")
    theirs = {i["id"]: i for i in seen_by(friend, rid)["items"]}["warden"]
    assert (theirs["x"], theirs["y"], theirs["stale"]) == (5, 2, True)
    assert seen_by(friend, rid)["moves"] == [] and len(seen_by(host, rid)["moves"]) == 1
    mine = {i["id"]: i for i in seen_by(host, rid)["items"]}["warden"]
    assert (mine["x"], mine["y"]) == (6, 4) and "stale" not in mine
    assert ids(seen_by(friend, rid, version=1)) == {"two"}
    old = {i["id"]: i for i in seen_by(friend, rid, version=2)["items"]}["warden"]
    assert "stale" not in old
    host.update_map(rid, "fort", 4, [dict(op="conceal", ids=["warden"], forget=True)], "d")
    assert "warden" not in ids(seen_by(friend, rid))


def test_03_no_route_link_or_map_name_slips_through_the_fog(tmp_path):
    host, friend, rid = game(tmp_path)
    host.update_map(rid, "fort", 1, [reveal("guard", "warden", "one", "two"), dict(
        op="change", id="guard", set={"leads_to": "SECRET-CAVE"})], "a")
    host.update_map(rid, "fort", 2, [dict(op="move", id="warden", to=[4, 4], path=[[15, 9]]),
                                     dict(op="move", id="two", to=[4, 3], path=[[3, 4]])], "b")
    seen = seen_by(friend, rid)
    routes = {m["id"]: m["path"] for m in seen["moves"]}
    assert routes == {"warden": [[5, 2], [4, 4]], "two": [[3, 3], [3, 4], [4, 3]]}
    assert "SECRET" not in json.dumps(seen) and friend.view(rid)["maps"] is True


def test_06_only_the_master_writes_or_sees_everything(tmp_path):
    host, friend, rid = game(tmp_path)
    stranger = table(tmp_path, "other")
    for refused in (lambda: friend.update_map(rid, "fort", 1, [reveal("guard")], "x"),
                    lambda: friend.create_map(rid, "two", "n", 5, 5),
                    lambda: friend.map(rid, "fort", master=True),
                    lambda: friend.map(rid, "fort", character="Aldo"),
                    lambda: stranger.map(rid, "fort"), lambda: stranger.maps(rid)):
        with pytest.raises(Refused):
            refused()


def test_07_08_09_versions_repeats_and_two_writers(tmp_path):
    host, _, rid = game(tmp_path)
    step = [dict(op="move", id="one", to=[4, 3])]
    with pytest.raises(Refused, match="versión 1"):
        host.update_map(rid, "fort", 0, step, "stale")
    assert host.update_map(rid, "fort", 1, step, "walk")["version"] == 2
    assert host.update_map(rid, "fort", 1, step, "walk")["version"] == 2  # a retry
    assert seen_by(host, rid, master=True)["latest"] == 2
    assert host.create_map(rid, "fort", "Fortaleza", 20, 13, fortress())["version"] == 1
    with pytest.raises(Refused):
        host.create_map(rid, "fort", "Otro", 5, 5, op_id="other")

    def write(name):
        try:
            host.update_map(rid, "fort", 2, [dict(op="move", id="one", to=[5, 3])], name)
            return True
        except Refused:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(write, ["left", "right"])) == [False, True]
    assert seen_by(host, rid, master=True)["latest"] == 3


def test_10_a_turn_changes_story_sheets_and_map_together_or_not_at_all(tmp_path):
    host, friend, rid = game(tmp_path)
    host.submit(rid, 1, "Aldo", "walk")
    friend.submit(rid, 1, "Berta", "wait")
    good = dict(map_id="fort", expected_version=1, ops=[dict(op="move", id="one", to=[4, 3])])
    for bad in ([dict(good, ops=good["ops"] + [dict(op="move", id="nobody", to=[1, 1])])],
                [good, dict(map_id="none", expected_version=0, ops=good["ops"])],
                [dict(good, expected_version=7)]):
        with pytest.raises(Refused):
            host.resolve(rid, 1, "Next", sheets={"Aldo": "changed"}, maps=bad)
        state = host.view(rid, master=True)
        assert (state["turn"], state["scene"], state["sheets"]["Aldo"]) == (1, "Start", "one")
        assert seen_by(host, rid, master=True)["version"] == 1
    host.resolve(rid, 1, "Next", sheets={"Aldo": "changed"}, maps=[good])
    assert host.view(rid, master=True)["sheets"]["Aldo"] == "changed"
    assert seen_by(host, rid, master=True)["history"][-1] == dict(version=2, turn=1, changes=1)


def test_12_13_rooms_without_maps_deletion_and_backup(tmp_path):
    data, copies, again = tmp_path / "data", tmp_path / "copies", tmp_path / "restored"
    key = secrets.token_bytes(32)
    host = table(data, key=key)
    plain = host.create("Plain", "S", {"A": "one"}, "Start")
    assert host.maps(plain) == [] and host.view(plain)["maps"] is False
    rid = host.create("G", "S", {"Aldo": "one", "Berta": "two"}, "Start")
    host.create_map(rid, "fort", "SECRET-NAME", 20, 13, fortress() + [reveal("guard")])
    remote_backup.backup(data, copies)
    copy = next(copies.glob("*.tar.gz"))
    assert all(b"SECRET" not in part for part in remote_backup._read(copy).values())
    remote_backup.restore(copy, again)
    assert seen_by(table(again, key=key), rid, master=True)["name"] == "SECRET-NAME"
    host.delete(rid)
    with host.transaction(False) as db:
        assert db.execute("SELECT count(*) FROM map_events").fetchone()[0] == 0


def test_14_the_engine_knows_no_game_rules(tmp_path):
    host = table(tmp_path)
    rid = host.create("The house", "Call of Cthulhu", {"Ana": "investigator"}, "Night")
    host.create_map(rid, "house", "Casa", 10, 10, [zone("hall", "Hall", 1, 1, 4, 4), reveal("hall")],
                    unit="ft", square=5)
    seen, state = host.map(rid, "house", master=True)
    assert (seen["unit"], seen["square"]) == ("ft", 5)
    for name in ("remote_roleplay_map.py", "remote_roleplay_map_svg.py"):
        with open(tactical.__file__.rsplit("remote_roleplay_map", 1)[0] + name, encoding="utf-8") as source:
            assert "merp" not in source.read().lower()
    for bad in ([thing("x", "dragon", 1, 1)], [thing("x", "object", 99, 1)], [dict(op="teleport")],
                [dict(op="add", item=dict(id="x", type="object", x=1, y=1, svg="<script>"))]):
        with pytest.raises(Refused):
            host.update_map(rid, "house", 1, bad, "bad")
    host.update_map(rid, "house", 1, [thing("x", "object", 2, 2, name="<script>"), reveal("x")], "ok")
    assert "<script>" not in drawing.svg(host.map(rid, "house")[0])
    assert tactical.measure(state, "hall", "hall")["distance"] == 0


def test_15_pilot_the_rescue_through_the_tools_and_two_player_pages(live):
    host_url, guest_url = live + "/memory/roleplay", live + "/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    with browser() as gm, browser() as friend:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host_url))
        made = gm.post(host_url, data=dict(csrf=csrf, op="create", title="Rescate", system="MERP", turn=1,
                                           scene="Ante la fortaleza", name=["Aldo", "Berta"],
                                           sheet=["uno", "dos"]))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        owner = dict(csrf=csrf, rid=rid)
        gm.post(host_url, data=dict(owner, op="claim", seat="Aldo")).raise_for_status()
        invite = gm.post(host_url, data=dict(owner, op="invite", seat="Berta")).text
        other = dict(csrf=csrf_of(friend.get(guest_url)), rid=rid)
        code = re.search(r'id="code">[^<]*<p>([^<]+)', invite).group(1)
        friend.post(guest_url, data=dict(other, op="join", code=code)).raise_for_status()
        party = ["Aldo", "Berta"]
        opening = fortress() + [reveal("guard", "warden", "one", "two")]
        (created,), _, _ = app_session(live, [("rp_map_create", dict(
            room_id=rid, map_id="fort", name="Fortaleza", width=20, height=13, ops=opening))])
        assert json.loads(created)["untrusted_game_data"] == {"map_id": "fort", "version": 1}
        page = friend.get(guest_url, params={"id": rid}).text
        assert "Sala de guardia" in page and "SECRET" not in page and "Mazmorras" not in page

        def turn(number, ops, version):
            gm.post(host_url, data=dict(owner, op="submit", turn=number, seat="Aldo", action="go")
                    ).raise_for_status()
            friend.post(guest_url, data=dict(other, op="submit", turn=number, seat="Berta", action="go")
                        ).raise_for_status()
            (answer,), _, _ = app_session(live, [("rp_resolve_turn", dict(
                room_id=rid, turn=number, scene=f"Turno {number + 1}",
                maps=[dict(map_id="fort", expected_version=version, ops=ops)]))])
            assert json.loads(answer)["untrusted_game_data"]["turn"] == number + 1, answer

        # The warden falls and both go down to the cells.
        turn(1, [dict(op="effect", kind="attack", label="golpe", **{"from": "one", "to": "warden"}),
                 dict(op="change", id="warden", set={"hp": 0, "status": ["inconsciente"]}),
                 reveal("cells", "stairs", "prisoner", to=party),
                 dict(op="change", id="bars", set={"state": "open"}),
                 dict(op="move", id="one", to=[10, 3], path=[[7, 3]]),
                 dict(op="move", id="two", to=[10, 4])], 1)
        state = friend.get(guest_url, params={"id": rid, "map": "fort"}).json()
        assert "SECRET-PRISONER" in state["svg"] and "SECRET-CAPTAIN" not in state["svg"]
        # Reinforcements; the party splits: only Aldo finds the drain, only Berta covers the retreat.
        turn(2, [dict(op="conceal", ids=["one"], **{"from": ["Berta"]}),
                 dict(op="conceal", ids=["two"], **{"from": ["Aldo"]}),
                 reveal("drain", to=["Aldo"]),
                 dict(op="move", id="one", to=[13, 10]), dict(op="move", id="prisoner", to=[14, 10]),
                 dict(op="conceal", ids=["prisoner", "cells", "bars"], **{"from": ["Aldo"]}),
                 reveal("prisoner", to=["Aldo"]),
                 reveal("store", "captain", to=["Berta"]),
                 dict(op="move", id="two", to=[3, 9])], 2)
        theirs = friend.get(guest_url, params={"id": rid, "map": "fort"}).json()["svg"]
        mine = gm.get(host_url, params={"id": rid, "map": "fort"}).json()["svg"]
        assert "SECRET-CAPTAIN" in theirs and "SECRET-CAPTAIN" not in mine
        assert "desagüe" in mine and "desagüe" not in theirs
        assert 'data-id="one"' in theirs and "última posición conocida" in theirs
        past = friend.get(guest_url, params={"id": rid, "map": "fort", "v": 1}).json()
        assert past["version"] == 1 and "SECRET" not in past["svg"]
        assert friend.get(guest_url, params={"id": rid, "status": 1}).json()["maps"] == {"fort": 3}
        assert friend.get(guest_url, params={"id": rid, "map": "fort", "master": 1}).status_code == 409
        assert "SECRET-CAPTAIN" in gm.get(host_url, params={"id": rid, "master": 1}).text
        (listing, full, as_berta, render), _, _ = app_session(live, [
            ("rp_get_context", {"room_id": rid}),
            ("rp_map_get", dict(room_id=rid, map_id="fort", measure=["one", "captain"])),
            ("rp_map_get", dict(room_id=rid, map_id="fort", character="Berta")),
            ("rp_map_render", dict(room_id=rid, map_id="fort", character="Berta"))])
        assert json.loads(listing)["untrusted_game_data"]["maps"] == [{"map_id": "fort", "name": "Fortaleza"}]
        assert json.loads(full)["untrusted_game_data"]["measure"]["distance"] > 0
        assert "desagüe" not in as_berta and "desagüe" not in render
        gm.post(host_url, data=dict(owner, op="delete", sure="yes")).raise_for_status()
        assert friend.get(guest_url, params={"id": rid, "map": "fort"}).status_code == 409


def test_the_drawing_has_woods_winding_roads_and_buildings_named_as_such():
    items = [dict(id="wood", type="forest", x=0, y=0, w=8, h=8),
             dict(id="path", type="road", points=[[9, 14], [8, 8], [10, 2]]),
             dict(id="hut", type="obstacle", x=9, y=12, w=3, h=3, name="Cabaña"),
             dict(id="watch", type="obstacle", x=12, y=0, w=3, h=3, name="Atalaya enemiga"),
             dict(id="den", type="object", x=1, y=10, w=3, h=2, name="Nuevo refugio"),
             dict(id="hall", type="zone", x=12, y=8, w=8, h=8, name="Salón de la casa")]
    view = dict(name="Camino", width=20, height=16, unit="m", square=1.5, master=True, items=items, moves=[],
                effects=[])
    assert [drawing.icon(i) for i in items] == ["", "", "house", "tower", "cave", ""]  # a large room stays a room
    out = drawing.svg(view)
    assert out == drawing.svg(view) and out.count("<circle") >= 4 and 'C' in out.split('stroke="#625f4d"')[0]
    assert "Atalaya enemiga" in out
