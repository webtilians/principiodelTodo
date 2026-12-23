"""Two web accounts and the GM's real MCP client, including repeated turn submission."""
import json
import re
import secrets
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
        gm.edit_sheet(rid, "B", "not mine")
    with pytest.raises(Refused):
        player.submit(rid, 1, "B", "mi contraseña es limonero-secreto-77")
    player.edit_sheet(rid, "B", "second")
    player.submit(rid, 1, "B", "secret move")
    with pytest.raises(Refused):
        player.edit_sheet(rid, "B", "too late")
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
        assert initial["sheets"]["A"] not in joined.text and initial["sheets"]["B"] in joined.text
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
            gm.post(url, data=dict(fields, op="sheet", sheet="changed")).raise_for_status()
            gm.post(url, data=dict(fields, op="submit", turn=1, action="Wait")).raise_for_status()
        assert gm.get(url, params={"id": rid, "status": 1}).json()["ready"]
        assert gm.get(url + "?id=" + rid).text.count("changed") == 2
