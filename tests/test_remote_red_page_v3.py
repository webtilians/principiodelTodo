"""The portal's network, served (/memory?view=red): to its owner only, with this memory, and no script but its engine."""
import json
import re

from src.infinito3 import remote_red
from tests.test_remote_accounts_v3 import server  # noqa: F401  # server is a fixture
from tests.test_remote_memory_page_v3 import browser, enter, memory_of

ATTACK = "Mi lema dice </script><script>alert(1)</script> & sigue así."


def test_the_network_is_this_memory_and_runs_only_its_engine(server):  # noqa: F811
    base, _, _ = server
    memory_of(base, "nora", ["Mi color favorito es el azul.", ATTACK])
    with browser() as client:
        listed = enter(client, base, "nora")
        assert 'href="/memory?view=red"' in listed.text  # in the menu of every page
        assert "<script" not in listed.text and "script-src" not in listed.headers["content-security-policy"]
        page = client.get(f"{base}/memory", params={"view": "red"})
        engine = client.get(f"{base}{remote_red.SCRIPT_PATH}")
    assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
    policy = page.headers["content-security-policy"]
    nonce = re.search(r"script-src 'nonce-([^']+)'", policy).group(1)
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy and "connect-src" not in policy
    assert re.findall(r"<script([^>]*)>", page.text) == [' type="application/json" id="red-data"',
                                                           f' nonce="{nonce}" src="{remote_red.script_address()}"']
    assert page.text.count("</script>") == 2  # the memory's words did not close anything
    data = json.loads(re.search(r'id="red-data">(.*?)</script>', page.text, re.S).group(1))
    memories = [item for f in data["families"] if f["id"] == "memoria" for item in f["items"]]
    assert {item["t"] for item in memories} == {"Mi color favorito es el azul.", ATTACK}
    app = data["sections"]["apps"]["items"][0]
    assert app["detail"].startswith("2 recuerdos firmados") and {item["a"] for item in memories} == {app["name"]}
    assert engine.status_code == 200 and engine.content == remote_red.script()
    assert engine.headers["content-type"].startswith("text/javascript") and engine.headers["x-content-type-options"] == "nosniff"
    with browser() as other:  # without signing in, the page asks for the password and shows nothing
        assert "red-data" not in other.get(f"{base}/memory", params={"view": "red"}).text
