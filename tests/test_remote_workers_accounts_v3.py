"""P3: INFINITO_WORKERS_ACCOUNTS, the accounts that may use workers once the flag is on.

Real accounts, grants, sealed repositories, ASGI routes, the real router and a loopback MCP server.
No real worker, credential or model call.
"""
import contextlib
import json
import socket
import threading
import time

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("starlette")
pytest.importorskip("mcp.server.mcpserver")
from starlette.applications import Starlette

from src.infinito3 import remote_device_workers as device_workers
from src.infinito3 import remote_workers as api
from src.infinito3.remote_accounts import Accounts, Grants
from src.infinito3.remote_memory import COOKIE, SESSION
from src.infinito3.remote_workers_page import PATH as PAGE
from tests.test_remote_workers_v3 import call

PASSWORD = "a sufficiently long testing password"
WORKER_TOOLS = {"worker_propose", "worker_delegate", "worker_recommend"}


def people_in(folder):
    accounts, grants = Accounts(folder), Grants(folder)
    found = {}
    for name in ("alice", "bob"):
        key, _ = accounts.create(name, PASSWORD)
        found[name] = {
            "key": key,
            "session": grants.issue(SESSION, client_id="", seconds=900, account=name, key=key,
                                    data={"csrf": "csrf-" + name}),
            # Credentials of the right kinds, as if enrolled earlier (or by an account later taken off the list).
            "worker": grants.issue(api.GRANT, client_id=f"{name}-worker", seconds=900, account=name,
                                   key=api.worker_key(key)),
            "device_worker": grants.issue(device_workers.GRANT, client_id=f"{name}-device", seconds=900,
                                          account=name, key=api.worker_key(key), data={"device_client": "x"}),
        }
    return accounts, grants, found


def test_the_list_is_read_strictly(monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", " Alice , bob,, ")
    assert api.allowed_accounts() == frozenset({"alice", "bob"})
    assert api.allowed("alice") and api.allowed("bob")
    assert not api.allowed("carol") and not api.allowed(None) and not api.allowed("")
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "")
    assert api.allowed_accounts() == frozenset() and not api.allowed("alice")
    monkeypatch.delenv("INFINITO_WORKERS_ACCOUNTS")
    assert not api.allowed("alice")


def test_enabled_needs_the_flag_https_and_someone_on_the_list(monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ENABLED", "1")
    monkeypatch.delenv("INFINITO_WORKERS_ACCOUNTS", raising=False)
    assert not api.enabled("https://example.test")  # the flag alone opens it to nobody
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    assert api.enabled("https://example.test")
    assert not api.enabled("http://example.test")
    monkeypatch.delenv("INFINITO_WORKERS_ENABLED")
    assert not api.enabled("https://example.test")  # the list alone does nothing


def test_an_account_on_the_list_enters_and_one_off_it_finds_no_route(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    accounts, grants, who = people_in(tmp_path)
    app = Starlette(routes=api.routes(accounts, grants))
    alice, bob = who["alice"], who["bob"]

    assert call(app, api.OWNER_PATH, method="GET", cookie=alice["session"])[0] == 200
    assert call(app, PAGE, method="GET", cookie=alice["session"])[0] == 200
    code, enrolled = call(app, api.OWNER_PATH, cookie=alice["session"], csrf="csrf-alice",
                          data={"action": "enroll", "capabilities": ["code.prepare"], "projects": ["app"]})
    assert code == 200
    assert call(app, api.WORKER_PATH, token=enrolled["token"], data={"action": "claim"}) == (200, {"job": None})

    # Bob is signed in with valid credentials of every kind, but is not on the list: as if workers were off.
    not_found = (404, "Not Found")
    assert call(app, api.OWNER_PATH, method="GET", cookie=bob["session"]) == not_found
    assert call(app, api.OWNER_PATH, cookie=bob["session"], csrf="csrf-bob",
                data={"action": "enroll", "capabilities": ["code.prepare"], "projects": ["app"]}) == not_found
    assert call(app, PAGE, method="GET", cookie=bob["session"]) == not_found
    assert call(app, api.WORKER_PATH, token=bob["worker"], data={"action": "claim"}) == not_found
    assert call(app, device_workers.PATH, token="any-device-token", worker_token=bob["device_worker"],
                data={"action": "claim"}) == not_found
    assert not (accounts.memory_folder("bob") / "workers.sealed").exists()
    # Without a valid credential nothing changes: the routes answer as before.
    assert call(app, api.OWNER_PATH, method="GET")[0] == 401
    assert call(app, api.WORKER_PATH, token="x" * 43, data={"action": "claim"})[0] == 401
    assert call(app, PAGE, method="GET")[0] == 303


def test_taking_an_account_off_the_list_stops_its_enrolled_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice,bob")
    accounts, grants, who = people_in(tmp_path)
    app = Starlette(routes=api.routes(accounts, grants))
    code, enrolled = call(app, api.OWNER_PATH, cookie=who["bob"]["session"], csrf="csrf-bob",
                          data={"action": "enroll", "capabilities": ["code.prepare"], "projects": ["app"]})
    assert code == 200
    assert call(app, api.WORKER_PATH, token=enrolled["token"], data={"action": "claim"})[0] == 200
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    assert call(app, api.WORKER_PATH, token=enrolled["token"], data={"action": "claim"})[0] == 404


@pytest.mark.parametrize("flag, listed, alice, bob", [
    # 409: Alice reaches the route; her test credential names no enrolled worker, so the claim is refused.
    ("1", "alice", 409, 404),
    ("1", "", 404, 404),  # an empty list: the routes are not even mounted
    (None, "alice", 404, 404),  # no flag: nobody
])
def test_the_real_router(tmp_path, monkeypatch, flag, listed, alice, bob):
    from src.infinito3.remote import People, build_app
    if flag:
        monkeypatch.setenv("INFINITO_WORKERS_ENABLED", flag)
    else:
        monkeypatch.delenv("INFINITO_WORKERS_ENABLED", raising=False)
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", listed)
    _, _, who = people_in(tmp_path)
    app = build_app(People(tmp_path), "https://example.test")
    assert call(app, api.WORKER_PATH, token=who["alice"]["worker"], data={"action": "claim"})[0] == alice
    assert call(app, api.WORKER_PATH, token=who["bob"]["worker"], data={"action": "claim"})[0] == bob
    assert call(app, PAGE, method="GET", cookie=who["bob"]["session"])[0] == 404
    assert call(app, PAGE, method="GET", cookie=who["alice"]["session"])[0] == (200 if alice != 404 else 404)


@contextlib.contextmanager
def serving(folder):
    import uvicorn
    from src.infinito3.remote import People, build_app
    people = People(folder)
    app = build_app(people, "https://example.test")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", people
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def rpc(base, path, token, method, params=None):
    httpx2 = pytest.importorskip("httpx2")
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-06-18"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    reply = httpx2.post(f"{base}{path}", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
                        headers=headers)
    assert reply.status_code == 200, reply.text
    return reply.json()["result"]


def listed_tools(base, path, token=None):
    return {tool["name"] for tool in rpc(base, path, token, "tools/list")["tools"]}


def test_mcp_tools_only_for_accounts_on_the_list(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ENABLED", "1")
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    accounts, grants, who = people_in(tmp_path)
    access = {name: grants.issue("access", client_id=f"{name}-assistant", seconds=900, account=name,
                                 key=who[name]["key"], data={"scopes": ["memory"]}) for name in who}
    with serving(tmp_path) as (base, people):
        assert WORKER_TOOLS <= listed_tools(base, "/mcp", access["alice"])
        bob_tools = listed_tools(base, "/mcp", access["bob"])
        assert not WORKER_TOOLS & bob_tools and "recall" in bob_tools
        arguments = {"project": "app", "capability": "code.prepare"}
        found = rpc(base, "/mcp", access["alice"], "tools/call", {"name": "worker_recommend", "arguments": arguments})
        assert json.loads(found["content"][0]["text"])["advisory_only"] is True
        for tool, args in (("worker_recommend", arguments),
                           ("worker_propose", {"request_key": "r-1", "capability": "code.prepare", "project": "app"}),
                           ("worker_delegate", {"policy_id": "p", "event_key": "e"})):
            refused = rpc(base, "/mcp", access["bob"], "tools/call", {"name": tool, "arguments": args})
            assert refused["isError"] is True and refused["content"][0]["text"] == f"Unknown tool: {tool}"
        assert not (accounts.memory_folder("bob") / "workers.sealed").exists()
        # A private address (no account) never sees them either.
        address = people.add("luis")
        assert not WORKER_TOOLS & listed_tools(base, f"/u/{address}/mcp")


def test_mcp_tools_not_registered_with_an_empty_list(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ENABLED", "1")
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "")
    _, grants, who = people_in(tmp_path)
    access = grants.issue("access", client_id="assistant", seconds=900, account="alice", key=who["alice"]["key"],
                          data={"scopes": ["memory"]})
    with serving(tmp_path) as (base, _):
        assert not WORKER_TOOLS & listed_tools(base, "/mcp", access)
