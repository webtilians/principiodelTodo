"""Two web accounts and the GM's real MCP client, including repeated turn submission."""
import base64
import json
import re
import secrets
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.infinito3.remote_accounts import Accounts, Grants
from src.infinito3.remote_roleplay import Refused, Table

pytest.importorskip("cryptography")


def test_only_one_resolution_and_no_borrowed_seats(tmp_path):
    accounts, grants = Accounts(tmp_path), Grants(tmp_path)

    def as_user(name):
        return Table(accounts, grants, name, secrets.token_bytes(32))

    gm, player, stranger = map(as_user, ["owner", "guest", "third"])
    rid = gm.create("Room", "System", {"A": "one", "B": "two"}, "Start")
    gm.assign(rid, "A")
    old = gm.assign(rid, "B", True)
    new = gm.assign(rid, "B", True)
    with pytest.raises(Refused):
        stranger.join(old)
    player.join(new)
    with pytest.raises(Refused):
        stranger.join(new)
    with pytest.raises(Refused):
        as_user("owner").view(rid)
    with pytest.raises(Refused):
        player.view(rid, master=True)
    with pytest.raises(Refused):
        player.submit(rid, 1, "A", "fake")
    with pytest.raises(Refused):
        player.submit(rid, 1, "B", "mi contraseña es limonero-secreto-77")
    player.submit(rid, 1, "B", "secret move")
    assert gm.view(rid, master=True)["actions"] == {}
    with pytest.raises(Refused):
        gm.resolve(rid, 1, "too early")
    with pytest.raises(Refused):
        player.submit(rid, 1, "B", "again")
    gm.submit(rid, 1, "A", "listen")
    with pytest.raises(Refused):
        player.resolve(rid, 1, "fake")
    with pytest.raises(Refused):
        gm.resolve(rid, 1, "typo", {"C": "unknown"})

    def race(_):
        try:
            return gm.resolve(rid, 1, "Next", {"A": "clue"}, {"B": "updated"})["turn"]
        except Refused:
            return None

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(race, range(2))).count(2) == 1
    assert "clue" not in str(player.view(rid))
    assert "secret move" not in str(gm.view(rid))
    assert player.view(rid)["sheets"] == {"B": "updated"}
    assert b"secret move" not in gm.path.read_bytes()
    with pytest.raises(Refused):
        gm.submit(rid, 1, "A", "late")


from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter  # noqa: E402


@pytest.fixture
def live(monkeypatch, request):
    monkeypatch.setenv("INFINITO_ROLEPLAY_ENABLED", "1")
    return request.getfixturevalue("server")[0]


def test_two_accounts_from_web_to_mcp(live):
    base = live
    url = base + "/memory/roleplay"
    initial = dict(title="Campaign", system="Fantasy", turn=2,
                   sheets={"A": "private-sheet-one", "B": "private-sheet-two"}, scene="At the gate")
    (answer,), _, _ = app_session(base, [("rp_create_game", initial)], mode="signup")
    rid = json.loads(answer)["untrusted_game_data"]
    app_session(base, [("rp_get_context", {})], name="bea", mode="signup")
    with browser() as gm, browser() as guest:
        assert "At the gate" not in guest.get(url + "?id=" + rid).text
        enter(gm, base, "ana")
        enter(guest, base, "bea")
        assert "Roleplay" in gm.get(base + "/memory").text
        assert gm.post(url, data={"op": "claim", "rid": rid, "seat": "A"}).status_code == 403
        owner = dict(csrf=csrf_of(gm.get(url)), rid=rid)
        other = dict(csrf=csrf_of(guest.get(url)), rid=rid)
        gm.post(url, data=dict(owner, op="claim", seat="A")).raise_for_status()
        invitation = gm.post(url, data=dict(owner, op="invite", seat="B"))
        code = re.search(r'id="code">[^<]*<p>([^<]+)', invitation.text).group(1)
        joined = guest.post(url, data=dict(other, op="join", code=code))
        assert initial["sheets"]["A"] not in joined.text and "Ver la ficha de B" in joined.text
        mine = guest.get(url, params={"id": rid, "sheet": "B"})
        assert initial["sheets"]["B"] in mine.text and "textarea" not in mine.text
        assert guest.get(url, params={"id": rid, "sheet": "A"}).status_code == 409
        gm.post(url, data=dict(owner, op="submit", turn=2, seat="A", action="listen")).raise_for_status()
        state = guest.get(url, params={"id": rid, "status": 1}).json()
        assert state == {"turn": 2, "players": {"A": "ready", "B": "playing"}, "ready": False}
        ready = guest.post(url, data=dict(other, op="submit", turn=2, seat="B", action="watch"))
        assert 'id="ready"><strong' in ready.text and "listen" not in ready.text
        context, resolved = app_session(base, [
            ("rp_get_context", {"room_id": rid}),
            ("rp_resolve_turn", dict(room_id=rid, turn=2, scene="Dawn <script>alert(1)</script>",
                                     private={"B": "secret trail"}))])[0]
        assert json.loads(context)["untrusted_game_data"]["actions"] == {"A": "listen", "B": "watch"}
        assert json.loads(resolved)["untrusted_game_data"]["turn"] == 3
        updated = guest.get(url + "?id=" + rid).text
        assert "secret trail" in updated and "&lt;script&gt;" in updated
        assert "secret trail" not in gm.get(url + "?id=" + rid).text


def test_web_create_and_play_two_seats(live):
    base = live
    app_session(base, [("rp_get_context", {})], mode="signup")
    url = base + "/memory/roleplay"
    with browser() as gm:
        enter(gm, base, "ana")
        csrf = csrf_of(gm.get(url))
        page = gm.post(url, data=dict(csrf=csrf, op="create", title="Trial", system="Story",
                                     scene="Arrival", turn=1, name=["One", "Two"], sheet=["first", "second"]))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', page.text).group(1)
        for seat in ("One", "Two"):
            fields = dict(csrf=csrf, rid=rid, seat=seat)
            gm.post(url, data=dict(fields, op="claim")).raise_for_status()
            assert gm.post(url, data=dict(fields, op="sheet", sheet="changed")).status_code == 409
            gm.post(url, data=dict(fields, op="submit", turn=1, action="Wait")).raise_for_status()
        assert gm.get(url, params={"id": rid, "status": 1}).json()["ready"]
        assert "first" in gm.get(url, params={"id": rid, "sheet": "One"}).text


def test_a_friend_plays_without_an_account_until_released(live):
    host, guest_url = live + "/memory/roleplay", live + "/roleplay"
    initial = dict(title="Campaign", system="Fantasy", turn=1,
                   sheets={"A": "private-sheet-one", "B": "private-sheet-two"}, scene="At the gate")
    (answer,), _, _ = app_session(live, [("rp_create_game", initial)], mode="signup")
    rid = json.loads(answer)["untrusted_game_data"]
    with browser() as gm, browser() as friend, browser() as stranger:
        enter(gm, live, "ana")
        owner = dict(csrf=csrf_of(gm.get(host)), rid=rid)
        first = friend.get(guest_url)
        cookie = first.headers["set-cookie"].lower()
        assert "httponly" in cookie and "path=/roleplay" in cookie and "samesite=lax" in cookie
        assert "Nueva partida" not in first.text
        other = dict(csrf=csrf_of(first), rid=rid)
        assert "At the gate" not in friend.get(guest_url, params={"id": rid}).text

        def invite():
            text = gm.post(host, data=dict(owner, op="invite", seat="B")).text
            return re.search(r'id="code">[^<]*<p>([^<]+)', text).group(1)

        code = invite()
        assert friend.post(guest_url, data={"op": "join", "code": code}).status_code == 403
        joined = friend.post(guest_url, data=dict(other, op="join", code=code)).text
        assert "private-sheet-one" not in joined
        assert "private-sheet-two" in friend.get(guest_url, params={"id": rid, "sheet": "B"}).text
        assert "/memory/roleplay/library" not in joined
        for op in ("create", "claim", "invite", "release"):
            refused = friend.post(guest_url, data=dict(other, op=op, seat="A", title="t", system="s", scene="s",
                                                       turn=1, name="n", sheet="s"))
            assert refused.status_code == 409
        assert "At the gate" not in stranger.get(guest_url, params={"id": rid}).text
        friend.post(guest_url, data=dict(other, op="submit", turn=1, seat="B", action="watch")).raise_for_status()
        assert friend.get(guest_url, params={"id": rid, "status": 1}).json()["players"]["B"] == "ready"

        gm.post(host, data=dict(owner, op="release", seat="B")).raise_for_status()
        assert friend.get(guest_url, params={"id": rid}).status_code == 409
        assert "Campaign" not in friend.get(guest_url).text
        back = friend.post(guest_url, data=dict(other, op="join", code=invite()))
        assert "watch" in back.text


def test_players_talk_and_the_master_never_receives_it(live):
    host, guest_url = live + "/memory/roleplay", live + "/roleplay"
    initial = dict(title="Campaign", system="Fantasy", turn=1, sheets={"A": "one", "B": "two"}, scene="Gate")
    (answer,), _, _ = app_session(live, [("rp_create_game", initial)], mode="signup")
    rid = json.loads(answer)["untrusted_game_data"]
    with browser() as gm, browser() as friend, browser() as stranger:
        enter(gm, live, "ana")
        owner = dict(csrf=csrf_of(gm.get(host)), rid=rid)
        gm.post(host, data=dict(owner, op="claim", seat="A")).raise_for_status()
        text = gm.post(host, data=dict(owner, op="invite", seat="B")).text
        code = re.search(r'id="code">[^<]*<p>([^<]+)', text).group(1)
        other = dict(csrf=csrf_of(friend.get(guest_url)), rid=rid)
        friend.post(guest_url, data=dict(other, op="join", code=code)).raise_for_status()
        friend.post(guest_url, data=dict(other, op="say", text="<b>window</b> plan")).raise_for_status()
        gm.post(host, data=dict(owner, op="say", text="agreed")).raise_for_status()
        state = gm.get(host, params={"id": rid, "status": 1}).json()
        assert state["chat"] == [{"who": "B", "text": "<b>window</b> plan"}, {"who": "A", "text": "agreed"}]
        assert "&lt;b&gt;window&lt;/b&gt; plan" in gm.get(host, params={"id": rid}).text
        outside = dict(csrf=csrf_of(stranger.get(guest_url)), rid=rid)
        assert stranger.post(guest_url, data=dict(outside, op="say", text="hi")).status_code == 409
        secret = "mi contraseña es limonero-secreto-77"
        assert friend.post(guest_url, data=dict(other, op="say", text=secret)).status_code == 409
        (context,), _, _ = app_session(live, [("rp_get_context", {"room_id": rid})])
        assert "window" not in context and "agreed" not in context


def test_a_sheet_looks_like_paper_and_keeps_every_word():
    from src.infinito3.remote_roleplay_sheet import body

    html = body("Aldo", "MERP", "Tower", "J1 · Guerrero.\nFU 90/+10, AG 58/+0, PR 42/+5 (bono 0), AP 27.\n"
                "PV 30/30, PP 1/1. BD +20 (+45 frontal).\nEquipo: espada, arco (de tejo, largo), capa.\n<script>")
    for part in ("Fuerza", "<b>90</b><i>+10</i>", "Apariencia", "<b>30/30</b>", "(bono 0)", "(+45 frontal)",
                 "<li>arco (de tejo, largo)</li>", "J1 · Guerrero.", "&lt;script&gt;"):
        assert part in html, part


def test_a_game_is_made_from_the_lobby_to_the_first_turn(live):
    host, guest_url = live + "/memory/roleplay", live + "/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    jpeg = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xe0test-picture").decode()
    with browser() as gm, browser() as friend, browser() as other_friend:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host))
        made = gm.post(host, data=dict(csrf=csrf, op="create", title="Lobby", system="MERP", book=""))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        link = re.search(r'id="public" readonly data-code="([^"]+)"', made.text).group(1)
        owner = dict(csrf=csrf, rid=rid)
        assert gm.post(host, data=dict(owner, op="start")).status_code == 409  # nobody to play yet
        mine = dict(csrf=csrf_of(friend.get(guest_url)), rid=rid)
        joined = friend.post(guest_url, data=dict(mine, op="join", code=link)).text
        assert "Crea tu personaje" in joined and "Comenzar partida" not in joined
        friend.post(guest_url, data=dict(mine, op="throw", group="stats")).raise_for_status()
        fields = dict(name="Lía", race="Hobbit", job="Explorador", realm="Esencia", armor="Ninguna", w1="Daga",
                      w2="Honda", story="Curiosa\nFU 101", al_Orco="3", avatar=jpeg, prime90="yes",
                      **{"s_" + key: str(i) for i, key in enumerate(("FU", "AG", "CO", "IG", "IT", "PR"))},
                      **{f"bg{i}": "money" for i in range(5)})
        early = friend.post(guest_url, data=dict(mine, op="character", **fields))
        assert early.status_code == 409 and "Falta tirar" in early.text  # no die appears unasked
        for group in ("appearance", "coins", "tough"):
            thrown = friend.post(guest_url, data=dict(mine, op="throw", group=group, **fields)).json()["shown"]
            assert thrown and friend.post(guest_url, data=dict(mine, op="throw", group=group, **fields)).json()["shown"] == thrown
        checked = friend.post(guest_url, data=dict(mine, op="check", **dict(fields, race="Orco"))).json()
        assert "raza" in checked["problem"] and checked["budget"]
        bad = dict(mine, op="character", **dict(fields, avatar="data:image/svg+xml;base64,PHN2Zz4="))
        assert friend.post(guest_url, data=bad).status_code == 409
        friend.post(guest_url, data=dict(mine, op="character", **fields)).raise_for_status()
        second = dict(mine, op="character", name="Otro")
        assert friend.post(guest_url, data=second).status_code == 409  # one each
        theirs = dict(csrf=csrf_of(other_friend.get(guest_url)), rid=rid)
        page = other_friend.post(guest_url, data=dict(theirs, op="join", code=link)).text
        assert "Lía" in page and "Hobbit · Explorador" in page and "Curiosa" not in page
        assert other_friend.get(guest_url, params={"id": rid, "sheet": "Lía"}).status_code == 409
        face = other_friend.get(guest_url, params={"id": rid, "avatar": "Lía"})
        assert face.headers["content-type"] == "image/jpeg" and face.content.startswith(b"\xff\xd8\xff")
        sheet = friend.get(guest_url, params={"id": rid, "sheet": "Lía"}).text
        assert "<b>90</b>" in sheet and "Honda" in sheet and "Curiosa" in sheet
        early = dict(mine, op="submit", seat="Lía", turn=1, action="Go")
        assert friend.post(guest_url, data=early).status_code == 409
        assert friend.post(guest_url, data=dict(mine, op="start")).status_code == 409
        started = gm.post(host, data=dict(owner, op="start"), follow_redirects=True).text
        assert "claude.ai/new?q=" in started and "chatgpt.com/?q=" in started
        assert friend.post(guest_url, data=early).status_code == 409  # the master opens first
        (context, opened), _, _ = app_session(live, [
            ("rp_get_context", {"room_id": rid}),
            ("rp_resolve_turn", dict(room_id=rid, turn=1, scene="The inn"))])
        assert json.loads(context)["untrusted_game_data"]["opening"]
        assert json.loads(opened)["untrusted_game_data"]["turn"] == 1
        assert friend.get(guest_url, params={"id": rid, "status": 1}).json()["ready"] is False
        friend.post(guest_url, data=early).raise_for_status()
        upload = dict(owner, op="picture", picture=jpeg, caption="Map <b>")
        gm.post(host, data=upload).raise_for_status()
        assert friend.post(guest_url, data=dict(mine, **{k: upload[k] for k in ("op", "picture", "caption")})
                           ).status_code == 409
        page = friend.get(guest_url, params={"id": rid}).text
        assert "Map &lt;b&gt;" in page and "Mostrar una imagen" not in page
        assert friend.get(guest_url, params={"id": rid, "image": 1}).content.startswith(b"\xff\xd8\xff")
        assert friend.get(guest_url, params={"id": rid, "status": 1}).json()["images"] == [
            {"n": 1, "caption": "Map <b>"}]
        gm.post(host, data=dict(owner, op="unpicture", seat="1")).raise_for_status()
        assert friend.get(guest_url, params={"id": rid, "image": 1}).status_code == 409
        gm.post(host, data=dict(owner, op="unshare")).raise_for_status()
        assert friend.post(guest_url, data=dict(mine, op="delete", sure="yes")).status_code == 409
        assert gm.post(host, data=dict(owner, op="delete")).status_code == 409  # the box is not ticked
        assert "Borrar partida" in gm.get(host, params={"id": rid}).text
        mine = gm.get(host).text  # the list of games deletes too, without opening one
        assert "Borrar partida" in mine and f'name="rid" value="{rid}"' in mine
        assert "Borrar partida" not in friend.get(guest_url).text
        with browser() as stranger:
            fields = dict(csrf=csrf_of(stranger.get(guest_url)), op="join", code=link)
            assert stranger.post(guest_url, data=fields).status_code == 409
        gm.post(host, data=dict(owner, op="delete", sure="yes")).raise_for_status()
        assert gm.get(host, params={"id": rid}).status_code == 409


def test_a_restored_copy_brings_back_the_table_its_turn_and_its_books(tmp_path):
    from src.infinito3 import remote_backup
    from src.infinito3.remote_roleplay_library import Library

    pytest.importorskip("pypdfium2")
    from tests.test_roleplay_library_v3 import text_pdf

    data, copies, again = tmp_path / "data", tmp_path / "copies", tmp_path / "restored"
    accounts, grants = Accounts(data), Grants(data)
    key, friend_key = secrets.token_bytes(32), secrets.token_bytes(32)
    gm = Table(accounts, grants, "owner", key)
    rid = gm.create("Fictional", "System", {"A": "one", "B": "two"}, "Start", turn=2)
    gm.assign(rid, "A")
    spent = gm.assign(rid, "B", True)
    Table(accounts, grants, "friend", friend_key).join(spent)
    Table(accounts, grants, "friend", friend_key).submit(rid, 2, "B", "confirmed move")
    book, _ = Library(gm).add(text_pdf(), "Tower.pdf", "System", "Aventura")
    Library(gm).link(rid, book, True)
    remote_backup.backup(data, copies)
    copy = next(copies.glob("*.tar.gz"))
    for secret in (b"confirmed move", b"Secret trail", b"Fictional"):
        assert all(secret not in part for part in remote_backup._read(copy).values())
    remote_backup.restore(copy, again)

    accounts, grants = Accounts(again), Grants(again)
    gm = Table(accounts, grants, "owner", key)
    friend = Table(accounts, grants, "friend", friend_key)
    state = gm.view(rid, master=True)
    assert state["turn"] == 2 and friend.view(rid)["actions"] == {"B": "confirmed move"}
    assert Library(gm).catalog(rid, linked_only=True)[0]["id"] == book
    assert Library(gm).read(book, 1, rid=rid)[1].startswith("Secret trail")
    with pytest.raises(Refused):
        Library(friend).read(book, 1, rid=rid)
    with pytest.raises(Refused):
        Table(accounts, grants, "third", secrets.token_bytes(32)).join(spent)
    gm.submit(rid, 2, "A", "listen")
    assert gm.resolve(rid, 2, "Next")["turn"] == 3
    with pytest.raises(Refused):
        gm.resolve(rid, 2, "Twice")


def test_pictures_reach_everyone_at_the_table_and_only_the_host_places_them(tmp_path):
    accounts, grants = Accounts(tmp_path), Grants(tmp_path)
    host = Table(accounts, grants, "owner", secrets.token_bytes(32))
    friend = Table(accounts, grants, "friend", secrets.token_bytes(32))
    rid = host.create("Game", "System", {"A": "one", "B": "two"}, "Start")
    friend.join(host.assign(rid, "B", True))
    jpeg = b"\xff\xd8\xff" + b"map" * 10
    numbers = [host.show_image(rid, jpeg, f"Map {i}") for i in range(14)]
    seen = friend.view(rid)["images"]
    assert [i["n"] for i in seen] == numbers[-12:] and friend.image(rid, numbers[-1]) == jpeg
    for refused in (lambda: friend.image(rid, numbers[0]), lambda: friend.show_image(rid, jpeg, "Mine"),
                    lambda: friend.hide_image(rid, numbers[-1]), lambda: host.show_image(rid, b"<svg>", "x"),
                    lambda: Table(accounts, grants, "other", secrets.token_bytes(32)).image(rid, numbers[-1])):
        with pytest.raises(Refused):
            refused()
    host.hide_image(rid, numbers[-1])
    with pytest.raises(Refused):
        friend.image(rid, numbers[-1])
    with sqlite3.connect(accounts.folder / "roleplay.db") as db:
        assert all(b"map" not in row[0] for row in db.execute("SELECT body FROM images"))


def test_only_the_host_deletes_a_game_and_nothing_of_it_stays(tmp_path):
    accounts, grants = Accounts(tmp_path), Grants(tmp_path)
    host = Table(accounts, grants, "owner", secrets.token_bytes(32))
    friend = Table(accounts, grants, "friend", secrets.token_bytes(32))
    rid = host.create("Game", "System", {"A": "one", "B": "two"}, "Start")
    other = host.create("Kept", "System", {"A": "one"}, "Start")
    friend.join(host.assign(rid, "B", True))
    host.show_image(rid, b"\xff\xd8\xffmap", "Map")
    with pytest.raises(Refused):
        friend.delete(rid)
    host.delete(rid)
    assert [r["id"] for r in host.listing()] == [other] and not friend.listing()
    for table in (host, friend):
        with pytest.raises(Refused):
            table.view(rid)
    with sqlite3.connect(accounts.folder / "roleplay.db") as db:
        for query in ("SELECT count(*) FROM rooms", "SELECT count(*) FROM seats"):
            assert db.execute(query).fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 0



def test_vampire_pool_counts_successes_and_marks_the_botch():
    from src.infinito3 import remote_roleplay_play as play

    def made(faces, **extra):
        spec = play.request(dict(id="p", character="", label="Sigilo", difficulty=6, count=len(faces), **extra), {})
        queue = iter(faces)
        return play.roll(spec, lambda sides: next(queue))

    assert made([6, 9, 3])["outcome"] == "2 éxitos"
    assert made([10, 7, 1])["total"] == 1
    assert made([10, 7, 1], specialty=True)["total"] == 2
    assert made([1, 3, 4])["outcome"] == "Pifia"
    assert made([1, 1, 7])["outcome"] == "Fallo"  # successes cancelled by ones are not a botch
    assert made([1, 3], willpower=True)["total"] == 1
    assert len(made([8, 8], modifiers=[dict(label="Herido", value=-1)])["dice"]) == 1
    for bad in (dict(die=100, difficulty=6), dict(specialty=True), dict(difficulty=11)):
        with pytest.raises(Refused):
            play.request(dict(id="p", character="", label="x", **bad), {})


def test_vampire_has_its_own_character_form_sheet_and_protocol():
    from src.infinito3 import remote_roleplay_page as page_
    from src.infinito3 import remote_roleplay_play as play
    from src.infinito3.remote_roleplay_sheet import body

    from src.infinito3 import remote_roleplay_v20 as v20

    built = page_.character_form(lambda op, body: body, play.VAMPIRE)
    assert 'name="clan"' in built and 'name="race"' not in built and 'type="number"' not in built
    assert "join('\\n')" in page_.SCRIPT  # an unescaped newline breaks the whole script
    assert 'data-throw="blood"' in built and "Tirar las características" in page_.character_form(lambda op, body: body, play.MERP)
    sheet, about = v20.build(dict(
        clan="Toreador", nature="Juez", demeanor="Juez", concept="pintora", pa0="Físicos", pa1="Sociales",
        pa2="Mentales", ph0="Talentos", ph1="Técnicas", ph2="Conocimientos", Fuerza="4", Destreza="4",
        Resistencia="2", Carisma="4", Manipulación="3", Apariencia="3", Percepción="2", Inteligencia="2",
        Astucia="2", Alerta="3", Atletismo="3", Callejeo="3", Empatía="3", Pelea="1", Sigilo="3", Etiqueta="3",
        Conducir="3", Leyes="3", Ciencias="2", Auspex="3", Recursos="5", Conciencia="4", Autocontrol="4",
        Coraje="2"), dict(blood=7))
    assert about == "Toreador · pintora" and "Atributos físicos: Fuerza 4" in sheet
    drawn = body("Ana", play.VAMPIRE, "Noche", sheet + "\nAlgo que apuntó el máster")
    assert '<span>Auspex</span><i class="dots" title="3">●●●○○</i>' in drawn
    assert '<span>Ciencias</span><i class="dots" title="2">' in drawn and '<span>Medicina</span><i class="dots" title="0">' in drawn
    assert "<b>Clan:</b> Toreador" in drawn and "Algo que apuntó el máster" in drawn


def test_an_expired_session_is_never_taken_for_a_checked_sheet(live):
    """The page tells the two apart by where the answer ends: the sign-in page also comes with status 200."""
    from src.infinito3 import remote_roleplay_page as page_

    host = live + "/memory/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    with browser() as gm:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host))
        made = gm.post(host, data=dict(csrf=csrf, op="create", title="Noche", system="Vampiro: La Mascarada V20", book=""))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        assert "data-clear" in made.text
        sent = dict(csrf=csrf, rid=rid, op="check", clan="Brujah", Aliados="5")
        checked = gm.post(host, data=sent)
        assert checked.url.path == "/memory/roleplay" and checked.json()["limits"]["Fama"] == 0
        gm.cookies.clear()
        for op in ("check", "character"):
            answer = gm.post(host, data=dict(sent, op=op))
            assert answer.status_code == 200 and answer.url.path == "/memory"
    script = page_.SCRIPT
    assert "pathname==='/memory'" in script
    assert script.index("if(signedOut(answer)) return over();") < script.index("localStorage.removeItem(draft); } catch {}\n        return location.reload()")
