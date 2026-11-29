"""P1: request limits for the worker routes, the owner page and the MCP worker tools.

One remote_workers.Limits per server, a fake clock, real sealed repositories and grants.
No real worker, network peer, credential or model call.
"""
import asyncio
import json
import socket
import threading
import time

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("starlette")
pytest.importorskip("mcp.server.mcpserver")
from starlette.applications import Starlette

from src.infinito3 import remote_workers as api
from src.infinito3.remote_accounts import Accounts, Grants
from src.infinito3.remote_memory import COOKIE, SESSION
from tests.test_remote_workers_v3 import w8_device

PASSWORD = "a sufficiently long testing password"


@pytest.fixture(autouse=True)
def allowed_accounts(monkeypatch):
    # The accounts allowed to use workers (P3, INFINITO_WORKERS_ACCOUNTS); without that check it changes nothing.
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice,bob")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def request(app, path, *, method="POST", data=None, cookie=None, token=None, csrf=None,
            worker_token=None, client="127.0.0.1", raw=None, content_type="application/json"):
    headers = [(b"content-type", content_type.encode())]
    if cookie is not None:
        headers.append((b"cookie", f"{COOKIE}={cookie}".encode()))
    if token is not None:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    if worker_token is not None:
        headers.append((b"x-infinito-worker", worker_token.encode()))
    if csrf is not None:
        headers.append((b"x-infinito-csrf", csrf.encode()))
    body = raw if raw is not None else json.dumps(data or {}).encode()
    events, sent = [], False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        events.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "https",
             "method": method, "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": headers, "client": (client, 12345), "server": ("example.test", 443)}
    asyncio.run(app(scope, receive, send))
    start = next(e for e in events if e["type"] == "http.response.start")
    answer = b"".join(e.get("body", b"") for e in events if e["type"] == "http.response.body")
    found = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    return start["status"], found, json.loads(answer) if answer.startswith(b"{") else answer.decode()


def make_world(tmp_path, **caps):
    clock = Clock()
    accounts, grants = Accounts(tmp_path), Grants(tmp_path)
    owners = {}
    for name in ("alice", "bob"):
        key, _ = accounts.create(name, PASSWORD)
        owners[name] = (grants.issue(SESSION, client_id="", seconds=900, account=name, key=key,
                                     data={"csrf": "csrf-" + name}), key)
    limits = api.Limits(clock, **caps)
    app = Starlette(routes=api.routes(accounts, grants, limits))
    return {"app": app, "accounts": accounts, "grants": grants, "owners": owners, "clock": clock,
            "limits": limits}


def as_tuple(world):
    """The shape tests/test_remote_workers_v3.py helpers expect."""
    return world["app"], world["accounts"], world["grants"], world["owners"]


def owner(world, action=None, who="alice", client="127.0.0.1", **args):
    session = world["owners"][who][0]
    return request(world["app"], api.OWNER_PATH, method="GET" if action is None else "POST",
                   data={"action": action, **args}, cookie=session, csrf="csrf-" + who, client=client)


def enroll(world, who="alice"):
    # Enrolment is an owner call: it spends the owner's allowance, not the worker's.
    status, _, result = owner(world, "enroll", who=who, capabilities=["code.prepare"], projects=["app"])
    assert status == 200
    return result


def claim(world, credential, client="127.0.0.1"):
    return request(world["app"], api.WORKER_PATH, token=credential["token"], data={"action": "claim"},
                   client=client)


def test_over_the_allowance_is_429_with_retry_after(tmp_path):
    world = make_world(tmp_path, worker=3)
    credential = enroll(world)
    for _ in range(3):
        assert claim(world, credential)[0] == 200
    status, headers, body = claim(world, credential)
    assert status == 429 and body == {"error": "rate_limited"}
    assert 1 <= int(headers["retry-after"]) <= 3600
    assert headers["cache-control"] == "no-store"
    world["clock"].now += int(headers["retry-after"])
    assert claim(world, credential)[0] == 200


def test_accounts_and_workers_do_not_affect_each_other(tmp_path):
    world = make_world(tmp_path, worker=2, account=8)
    first, second, other = enroll(world), enroll(world), enroll(world, "bob")  # alice's account: 2
    assert [claim(world, first)[0] for _ in range(3)] == [200, 200, 429]  # 4
    # The worker over its allowance did not spend its account's: its sibling still has room.
    assert [claim(world, second)[0] for _ in range(2)] == [200, 200]  # 6
    assert [claim(world, other)[0] for _ in range(2)] == [200, 200]  # Bob's own account
    assert [owner(world)[0] for _ in range(3)] == [200, 200, 429]  # 8, then full whatever the route
    assert claim(world, second)[0] == 429
    assert owner(world, who="bob")[0] == 200


def test_allowance_is_shared_between_routes(tmp_path):
    from src.infinito3.remote_workers_page import PATH
    world = make_world(tmp_path, owner=3)
    session = world["owners"]["alice"][0]
    assert owner(world)[0] == 200  # owner JSON API
    assert request(world["app"], PATH, method="GET", cookie=session)[0] == 200  # portal page
    assert owner(world, "propose", request_key="r-1", capability="code.prepare", project="app")[0] == 200
    status, headers, page = request(world["app"], PATH, method="GET", cookie=session)
    assert status == 429 and "Demasiadas peticiones" in page and int(headers["retry-after"]) >= 1
    assert headers["x-frame-options"] == "DENY"
    assert owner(world)[0] == 429


def test_worker_and_device_routes_share_the_account_allowance(tmp_path):
    from src.infinito3.remote_device_workers import PATH
    world = make_world(tmp_path, account=4)
    device_token = w8_device(as_tuple(world))
    status, _, device_worker = owner(world, "enroll_device", device_client="device-client-1")
    assert status == 200  # account: 1
    credential = enroll(world)  # account: 2
    assert claim(world, credential)[0] == 200  # account: 3
    assert request(world["app"], PATH, token=device_token, worker_token=device_worker["token"],
                   data={"action": "claim"})[0] == 200  # account: 4
    assert request(world["app"], PATH, token=device_token, worker_token=device_worker["token"],
                   data={"action": "claim"})[0] == 429
    assert claim(world, credential)[0] == 429


def test_a_refusal_never_opens_or_changes_the_repository(tmp_path, monkeypatch):
    from src.infinito3.remote_device_workers import PATH
    from src.infinito3.remote_workers_store import SealedOrchestrator
    world = make_world(tmp_path, worker=1, owner=3)
    device_token = w8_device(as_tuple(world))
    device_worker = owner(world, "enroll_device", device_client="device-client-1")[2]
    credential = enroll(world)
    assert claim(world, credential)[0] == 200
    assert request(world["app"], PATH, token=device_token, worker_token=device_worker["token"],
                   data={"action": "claim"})[0] == 200
    assert owner(world, "propose", request_key="r-1", capability="code.prepare", project="app")[0] == 200
    sealed = world["accounts"].memory_folder("alice") / "workers.sealed"
    before = (sealed.read_bytes(), sealed.stat().st_mtime_ns)

    def opened(*args, **kwargs):
        raise AssertionError("the repository was opened for a refused request")

    monkeypatch.setattr(SealedOrchestrator, "_tx", opened)
    assert claim(world, credential)[0] == 429
    assert request(world["app"], PATH, token=device_token, worker_token=device_worker["token"],
                   data={"action": "claim"})[0] == 429
    assert owner(world, "propose", request_key="r-2", capability="code.prepare", project="app")[0] == 429
    assert (sealed.read_bytes(), sealed.stat().st_mtime_ns) == before


def test_repeated_invalid_credentials_are_refused_unchecked(tmp_path):
    world = make_world(tmp_path, failures=5)
    credential = enroll(world)
    forged = {"token": "x" * 43}
    assert [claim(world, forged, client="203.0.113.9")[0] for _ in range(5)] == [401] * 5
    status, headers, _ = claim(world, forged, client="203.0.113.9")
    assert status == 429 and int(headers["retry-after"]) >= 1
    # Past the limit nothing from that address is checked, a valid credential included.
    assert claim(world, credential, client="203.0.113.9")[0] == 429
    # Bad owner sessions and device credentials count the same way.
    assert request(world["app"], api.OWNER_PATH, method="GET", cookie="forged", client="203.0.113.9")[0] == 429
    assert request(world["app"], "/api/devices/v1/work", token="d" * 43, worker_token="w" * 43,
                   data={"action": "claim"}, client="203.0.113.9")[0] == 429
    # Another address is not affected, and an hour later the address may try again.
    assert claim(world, credential, client="198.51.100.7")[0] == 200
    world["clock"].now += 3600
    assert claim(world, credential, client="203.0.113.9")[0] == 200


def test_failures_of_one_ipv6_network_count_together(tmp_path):
    world = make_world(tmp_path, failures=2)
    forged = {"token": "x" * 43}
    assert claim(world, forged, client="2001:db8:1:2::1")[0] == 401
    assert claim(world, forged, client="2001:db8:1:2::ffff")[0] == 401
    assert claim(world, forged, client="2001:db8:1:2:abcd::9")[0] == 429
    assert claim(world, forged, client="2001:db8:1:3::1")[0] == 401


def test_failure_table_stays_bounded(monkeypatch):
    monkeypatch.setattr(api, "MAX_ADDRESSES", 50)
    clock = Clock()
    limits = api.Limits(clock, failures=3)
    for n in range(500):
        clock.now += 1
        limits.failed(f"10.0.{n // 256}.{n % 256}")
    assert len(limits.failures.times) <= 50
    assert limits.blocked("10.0.1.243") == 0  # the latest address is remembered, under its limit
    for _ in range(2):
        limits.failed("10.0.1.243")
    assert limits.blocked("10.0.1.243") > 0


def test_normal_polling_and_heartbeats_are_never_throttled():
    """A day of a W5 worker at its real cadence (worker_client.POLL and RENEW), with defaults:
    idle claims every 10 s, a 4-hour job renewed every 5 s, reports and owner checks."""
    from src.infinito3 import worker_client
    clock = Clock()
    limits = api.Limits(clock)
    refused = 0
    for second in range(0, 24 * 3600, 5):
        clock.now = 1000.0 + second
        running = 8 * 3600 <= second < 12 * 3600
        if running and second % worker_client.RENEW == 0:
            refused += bool(limits.worker("alice", "w1"))
        elif not running and second % worker_client.POLL == 0:
            refused += bool(limits.worker("alice", "w1"))
        if second % 60 == 0:
            refused += bool(limits.owner("alice"))  # the owner's page or an assistant, once a minute
    assert refused == 0


def test_several_busy_workers_of_one_account_fit_its_allowance():
    """Four workers of one account renewing a lease every 5 s for an hour, plus the owner's
    page every 10 s: within ACCOUNT_PER_HOUR with room to spare (documented in the W4 doc)."""
    clock = Clock()
    limits = api.Limits(clock)
    refused = 0
    for second in range(0, 3600, 5):
        clock.now = 1000.0 + second
        for worker in ("w1", "w2", "w3", "w4"):
            refused += bool(limits.worker("alice", worker))
        if second % 10 == 0:
            refused += bool(limits.owner("alice"))
    assert refused == 0
    assert 4 * 720 + 360 < api.ACCOUNT_PER_HOUR


def test_routes_poll_every_ten_seconds_for_over_an_hour(tmp_path):
    world = make_world(tmp_path)
    credential = enroll(world)
    for _ in range(400):  # more than one hour of idle polling
        world["clock"].now += 10
        status, _, body = claim(world, credential)
        assert (status, body) == (200, {"job": None})


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    """The real server (remote.build_app) with an HTTPS issuer and workers on, over loopback HTTP."""
    import uvicorn
    from src.infinito3 import remote
    monkeypatch.setenv("INFINITO_WORKERS_ENABLED", "1")
    made, original = [], api.Limits

    def small(*args, **kwargs):
        made.append(original(owner=2))
        return made[-1]

    monkeypatch.setattr(api, "Limits", small)
    people = remote.People(tmp_path)
    app = remote.build_app(people, "https://example.test")
    assert len(made) == 1  # one allowance for the whole server
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", tmp_path
    server.should_exit = True
    thread.join(timeout=10)


def test_mcp_worker_tools_share_the_owner_allowance(live_server):
    httpx2 = pytest.importorskip("httpx2")
    base, folder = live_server
    accounts, grants = Accounts(folder), Grants(folder)
    key, _ = accounts.create("alice", PASSWORD)
    access = grants.issue("access", client_id="assistant", seconds=900, account="alice", key=key,
                          data={"scopes": ["memory"]})
    session = grants.issue(SESSION, client_id="", seconds=900, account="alice", key=key, data={"csrf": "c"})

    def recommend():
        reply = httpx2.post(f"{base}/mcp", json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "worker_recommend", "arguments": {"project": "app", "capability": "code.prepare"}}},
            headers={"authorization": f"Bearer {access}", "accept": "application/json, text/event-stream",
                     "mcp-protocol-version": "2025-06-18"})
        assert reply.status_code == 200, reply.text
        return reply.json()["result"]["content"][0]["text"]

    assert json.loads(recommend())["advisory_only"] is True
    assert httpx2.get(f"{base}{api.OWNER_PATH}", cookies={COOKIE: session}).status_code == 200
    assert recommend().startswith("Not now: too many worker requests")
    refused = httpx2.get(f"{base}{api.OWNER_PATH}", cookies={COOKIE: session})
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) >= 1
