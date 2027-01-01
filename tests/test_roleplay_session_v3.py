"""A table outlives the memory page's 15 minutes, opens nothing but the tables, and ends when the person leaves."""
import re
import time

import pytest

pytest.importorskip("uvicorn")
from src.infinito3 import remote_memory, remote_roleplay_page as page_  # noqa: E402
from src.infinito3.remote_accounts import Grants  # noqa: E402
from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter  # noqa: E402
from tests.test_remote_roleplay_v3 import live  # noqa: E402,F401


def portal_expires(client):
    client.cookies.delete(remote_memory.COOKIE)


def locked(client, base):
    return 'type="password"' in client.get(base + "/memory").text


def test_the_table_goes_on_and_the_memory_closes(live):  # noqa: F811
    host = live + "/memory/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    with browser() as gm:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host))
        made = gm.post(host, data=dict(csrf=csrf, op="create", title="Larga", system="MERP", turn=1, scene="Noche",
                                       name=["Aldo", "Berta"], sheet=["uno", "dos"]))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        portal_expires(gm)
        assert locked(gm, live)
        assert gm.get(host, params={"id": rid, "status": 1}).json()["turn"] == 1
        claimed = gm.post(host, data=dict(csrf=csrf, rid=rid, op="claim", seat="Aldo"))  # the page already open
        assert claimed.url.path == "/memory/roleplay" and "(tú)" in claimed.text
        # The token of the games is not one of the memory page's.
        token = gm.cookies.get(page_.SESSION_COOKIE)
        with browser() as thief:
            thief.cookies.set(remote_memory.COOKIE, token)
            assert locked(thief, live)
            assert thief.get(host).url.path == "/memory"
        # Signing in again keeps the page that was open valid.
        enter(gm, live, "ana")
        assert gm.post(host, data=dict(csrf=csrf, rid=rid, op="say", text="Hola")).status_code == 200
        gone = gm.post(host, data=dict(csrf=csrf, op="signout"))
        assert gone.url.path == "/memory" and locked(gm, live)
        gm.cookies.set(page_.SESSION_COOKIE, token)
        assert gm.get(host).url.path == "/memory"


def test_leaving_the_memory_page_or_entering_as_another_ends_it(live):  # noqa: F811
    host = live + "/memory/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    app_session(live, [("rp_get_context", {})], name="bea", mode="signup")
    with browser() as one:
        enter(one, live, "ana")
        one.post(host, data=dict(csrf=csrf_of(one.get(host)), op="create", title="De Ana", system="MERP", turn=1,
                                 scene="Noche", name=["Aldo"], sheet=["uno"]))
        token = one.cookies.get(page_.SESSION_COOKIE)
        portal_expires(one)
        enter(one, live, "bea")
        assert "De Ana" not in one.get(host).text
        portal_expires(one)
        enter(one, live, "ana")
        assert "De Ana" in one.get(host).text
        token = one.cookies.get(page_.SESSION_COOKIE)
        one.post(live + "/memory", data=dict(action="signout", csrf=csrf_of(one.get(live + "/memory"))))
        one.cookies.clear()
        one.cookies.set(page_.SESSION_COOKIE, token)
        assert one.get(host).url.path == "/memory"


def test_a_grant_is_extended_only_while_it_lives(tmp_path):
    grants = Grants(tmp_path)
    alive = grants.issue("roleplay-session", client_id="", seconds=60, account="ana", key=b"k" * 32)
    dead = grants.issue("roleplay-session", client_id="", seconds=-1, account="ana", key=b"k" * 32)
    for token in (alive, dead):
        grants.extend(token, 3600)
    assert grants.find("roleplay-session", alive)["expires"] > time.time() + 3000
    assert grants.find("roleplay-session", dead) is None
    other = grants.issue("memory-session", client_id="", seconds=60, account="ana", key=b"k" * 32)
    grants.drop_kind("ana", "roleplay-session")
    assert grants.find("roleplay-session", alive) is None and grants.find("memory-session", other)


def test_the_host_knows_a_private_roll_is_missing_but_not_whose(live):  # noqa: F811
    host = live + "/memory/roleplay"
    app_session(live, [("rp_get_context", {})], mode="signup")
    with browser() as gm, browser() as friend:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host))
        made = gm.post(host, data=dict(csrf=csrf, op="create", title="Dados", system="MERP", turn=1, scene="Noche",
                                       name=["Aldo", "Berta"], sheet=["uno", "dos"]))
        rid = re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1)
        gm.post(host, data=dict(csrf=csrf, rid=rid, op="claim", seat="Aldo"))
        invite = gm.post(host, data=dict(csrf=csrf, rid=rid, op="invite", seat="Berta")).text
        mine = csrf_of(friend.get(live + "/roleplay"))
        friend.post(live + "/roleplay", data=dict(csrf=mine, op="join", code=re.search(
            r'id="code">[^<]*<p>([^<]+)', invite).group(1)))
        app_session(live, [("rp_roll_request", dict(room_id=rid, turn=1, rolls=[
            dict(id="s", character="Berta", label="Sigilo")]))])
        ask = {"id": rid, "status": 1}
        seen, hers = gm.get(host, params=ask).json(), friend.get(live + "/roleplay", params=ask).json()
        assert seen["owed"] is True and "rolls" not in seen and "asked" not in seen
        assert hers["asked"] == 1 and "owed" not in hers
        page = friend.get(live + "/roleplay", params={"id": rid})
        assert 'id="sound"' in page.text and "worker-src blob:" in page.headers["content-security-policy"]
        friend.post(live + "/roleplay", data=dict(csrf=mine, rid=rid, op="roll", seat="s"))
        assert "owed" not in gm.get(host, params=ask).json()
