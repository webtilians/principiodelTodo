"""W4 contract tests. Real sealed account repository, dedicated grants, ASGI routes.
No real worker, subprocess, credential or model call.
"""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("starlette")
pytest.importorskip("mcp.server.mcpserver")
from starlette.applications import Starlette

from src.infinito3 import remote_workers as api
from src.infinito3.remote_accounts import Accounts, Grants
from src.infinito3.remote_memory import COOKIE, SESSION
from src.infinito3.remote_workers_store import SealedOrchestrator
from src.infinito3.worker_orchestrator import Refused


def call(app, path, *, method="POST", data=None, cookie=None, token=None, csrf=None, raw=None, content_type="application/json", worker_token=None):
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
    events = []
    received = False

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        events.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "scheme": "https", "method": method, "path": path, "raw_path": path.encode(),
             "query_string": b"", "root_path": "", "headers": headers,
             "client": ("127.0.0.1", 12345), "server": ("example.test", 443)}
    asyncio.run(app(scope, receive, send))
    status = next(e["status"] for e in events if e["type"] == "http.response.start")
    response = b"".join(e.get("body", b"") for e in events if e["type"] == "http.response.body")
    return status, json.loads(response) if response.startswith(b"{") else response.decode()


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice,bob")  # P3: the accounts that may use workers
    accounts = Accounts(tmp_path)
    grants = Grants(tmp_path)
    owners = {}
    for name in ("alice", "bob"):
        key, _ = accounts.create(name, "a sufficiently long testing password")
        session = grants.issue(SESSION, client_id="", seconds=900, account=name, key=key,
                               data={"csrf": "csrf-" + name})
        owners[name] = (session, key)
    app = Starlette(routes=api.routes(accounts, grants))
    return app, accounts, grants, owners


def owner(world, action=None, who="alice", **args):
    app, _, _, owners = world
    return call(app, api.OWNER_PATH, method="GET" if action is None else "POST",
                data={"action": action, **args}, cookie=owners[who][0], csrf="csrf-" + who)


def enroll(world, who="alice"):
    code, result = owner(world, "enroll", who=who, capabilities=["code.prepare"], projects=["app"])
    assert code == 200
    return result


def propose(world, who="alice"):
    code, result = owner(world, "propose", who=who, request_key="order-1", capability="code.prepare", project="app")
    assert code == 200
    return result["job"]


def worker(world, credential, action, **args):
    return call(world[0], api.WORKER_PATH, token=credential["token"], data={"action": action, **args})


def test_flag_default_off_and_https_only(monkeypatch):
    monkeypatch.delenv("INFINITO_WORKERS_ENABLED", raising=False)
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", "alice")
    assert not api.enabled("https://example.test")
    monkeypatch.setenv("INFINITO_WORKERS_ENABLED", "1")
    assert not api.enabled("http://example.test")
    assert api.enabled("https://example.test")
    monkeypatch.setenv("INFINITO_WORKERS_ACCOUNTS", " , ")
    assert not api.enabled("https://example.test")


def test_owner_cookie_csrf_and_worker_grant_are_separate(world):
    app, _, grants, owners = world
    assert call(app, api.OWNER_PATH, method="GET")[0] == 401
    assert call(app, api.OWNER_PATH, cookie=owners["alice"][0], data={"action": "enroll"})[0] == 403
    assert call(app, api.OWNER_PATH, cookie=owners["alice"][0], csrf="wrong", data={"action": "enroll"})[0] == 403
    memory_token = grants.issue("access", client_id="ordinary", seconds=900, account="alice",
                                key=owners["alice"][1], data={"scopes": ["memory"]})
    assert call(app, api.WORKER_PATH, token=memory_token, data={"action": "claim"})[0] == 401
    credential = enroll(world)
    assert grants.find("access", credential["token"]) is None
    assert grants.find(api.GRANT, credential["token"])["key"] == api.worker_key(owners["alice"][1])
    assert grants.find(api.GRANT, credential["token"])["key"] != owners["alice"][1]
    assert grants.find(SESSION, credential["token"]) is None
    assert call(app, api.OWNER_PATH, token=credential["token"], data={"action": "approve"})[0] == 401
    assert worker(world, credential, "approve", job="fake")[0] == 409
    assert owner(world)[1]["csrf"] == "csrf-alice"
    assert "token" not in json.dumps(owner(world)[1])


def test_authenticated_end_to_end_and_idempotent_request(world):
    credential = enroll(world)
    identifier = propose(world)
    assert propose(world) == identifier
    assert worker(world, credential, "claim") == (200, {"job": None})
    assert owner(world, "approve", job=identifier)[0] == 200
    code, claimed = worker(world, credential, "claim")
    assert code == 200 and claimed["job"]["id"] == identifier
    fence = claimed["job"]["fence"]
    assert worker(world, credential, "heartbeat", job=identifier, fence=fence)[0] == 200
    code, result = worker(world, credential, "report", job=identifier, fence=fence,
                          outcome="completed", artifact="commit-abc")
    assert code == 200 and result["job"]["state"] == "review"
    assert worker(world, credential, "report", job=identifier, fence=fence,
                  outcome="completed", artifact="commit-abc") == (code, result)
    assert owner(world, "verify", job=identifier, accepted=True)[1]["job"]["state"] == "succeeded"
    assert owner(world, "history", job=identifier)[1]["history"][-1]["state"] == "succeeded"


def test_identity_and_tenant_are_never_taken_from_payload(world):
    alice, bob = enroll(world), enroll(world, "bob")
    identifier = propose(world)
    owner(world, "approve", job=identifier)
    assert worker(world, bob, "claim") == (200, {"job": None})
    assert owner(world, "approve", who="bob", job=identifier)[0] == 409
    assert worker(world, bob, "claim", account="alice")[0] == 409
    assert worker(world, bob, "claim", worker=alice["worker"])[0] == 409
    assert worker(world, alice, "claim")[1]["job"]["id"] == identifier
    assert worker(world, bob, "report", job=identifier, fence=1, outcome="completed")[0] == 409


def test_revocation_and_expired_or_dropped_grants(world):
    credential = enroll(world)
    identifier = propose(world)
    owner(world, "approve", job=identifier)
    worker(world, credential, "claim")
    assert owner(world, "revoke", worker=credential["worker"])[0] == 200
    assert worker(world, credential, "heartbeat", job=identifier, fence=1)[0] == 401
    assert worker(world, credential, "claim")[0] == 401
    assert owner(world)[1]["jobs"][0]["state"] == "uncertain"
    world[2].drop(credential["token"])
    assert worker(world, credential, "claim")[0] == 401


def test_bounded_payload_and_strict_fields(world):
    credential = enroll(world)
    assert call(world[0], api.WORKER_PATH, token=credential["token"], raw=b"x" * (api.MAX_BODY + 1))[0] == 413
    assert call(world[0], api.WORKER_PATH, token=credential["token"], raw=b"[1]")[0] == 400
    assert worker(world, credential, "claim", unexpected="a")[0] == 409
    assert owner(world, "propose", request_key="x", capability="shell.exec", project="app")[0] == 409


def test_snapshot_is_sealed_and_reopens_after_restart(world):
    _, accounts, _, owners = world
    credential = enroll(world)
    identifier = propose(world)
    owner(world, "approve", job=identifier)
    folder = accounts.memory_folder("alice")
    path = folder / "workers.sealed"
    blob = path.read_bytes()
    assert blob.startswith(b"WKR1")
    assert b"code.prepare" not in blob and identifier.encode() not in blob
    assert credential["token"].encode() not in blob
    store = SealedOrchestrator(folder, api.worker_key(owners["alice"][1]), "alice")
    assert store.get("alice", identifier)["state"] == "queued"
    with pytest.raises(ValueError, match="authentication"):
        SealedOrchestrator(folder, api.worker_key(owners["bob"][1]), "alice").overview()
    with pytest.raises(ValueError, match="authentication"):
        SealedOrchestrator(folder, api.worker_key(owners["alice"][1]), "bob").overview()
    assert sorted(p.name for p in folder.glob("*workers*")) == ["workers.lock", "workers.sealed"]


def test_concurrent_authenticated_claims_only_one_wins(world):
    first, second = enroll(world), enroll(world)
    identifier = propose(world)
    owner(world, "approve", job=identifier)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda c: worker(world, c, "claim"), (first, second)))
    assert all(code == 200 for code, _ in results)
    assert [r["job"]["id"] for _, r in results if r["job"]] == [identifier]


def test_failed_snapshot_write_does_not_publish_partial_state(world, monkeypatch):
    _, accounts, _, owners = world
    identifier = propose(world)
    folder = accounts.memory_folder("alice")
    store = SealedOrchestrator(folder, api.worker_key(owners["alice"][1]), "alice")
    original = (folder / "workers.sealed").read_bytes()
    def fail(*args, **kw):
        raise OSError("simulated disk failure")
    monkeypatch.setattr("src.infinito3.remote_workers_store.os.replace", fail)
    with pytest.raises(OSError):
        store.approve("alice", identifier)
    assert (folder / "workers.sealed").read_bytes() == original
    assert store.get("alice", identifier)["state"] == "proposed"


def test_real_router_flag_and_worker_cannot_enter_mcp(world, monkeypatch):
    from src.infinito3.remote import People, build_app
    _, accounts, _, owners = world
    credential = enroll(world)
    # Accounts/Grants live in the same folder as People; use actual router, not just route functions.
    people = People(accounts.folder)
    monkeypatch.delenv("INFINITO_WORKERS_ENABLED", raising=False)
    off = build_app(people, "https://example.test")
    assert call(off, api.WORKER_PATH, token=credential["token"], data={"action": "claim"})[0] == 404
    monkeypatch.setenv("INFINITO_WORKERS_ENABLED", "1")
    on = build_app(people, "https://example.test")
    assert call(on, api.WORKER_PATH, token=credential["token"], data={"action": "claim"})[0] == 200
    assert call(on, "/mcp", token=credential["token"])[0] == 401


def test_w5_client_real_authenticated_asgi_lifecycle(world, tmp_path):
    from src.infinito3 import worker_client as w
    code, credential = owner(world, "enroll", capabilities=["code.review"], projects=["app"])
    assert code == 200
    code, proposed = owner(world, "propose", request_key="w5-review", capability="code.review", project="app")
    assert code == 200
    identifier = proposed["job"]
    root = tmp_path / "test-worktree"
    root.mkdir()
    (root / "sample.py").write_text("raise RuntimeError('not executed')\n", encoding="utf-8")

    class ASGITransport:
        def call(self, action, **args):
            status, result = worker(world, credential, action, **args)
            if status != 200:
                raise w.Halt("request refused")
            return result

    adapter = w.StaticReview({"app": w.Project(root, ("sample.py",))}, tmp_path / "local-artifacts")
    client = w.Client(ASGITransport(), credential["worker"], adapter)
    assert not client.once()
    assert owner(world, "approve", job=identifier)[0] == 200
    assert client.once()
    row = owner(world)[1]["jobs"][0]
    assert row["state"] == "review" and row["result"]["outcome"] == "completed"
    assert owner(world, "verify", job=identifier, accepted=True)[1]["job"]["state"] == "succeeded"


def test_w5_owner_page_forms_and_one_time_token(world):
    from urllib.parse import urlencode
    from src.infinito3.remote_workers_page import PATH
    app, _, _, owners = world
    cookie = owners["alice"][0]

    def submit(**fields):
        return call(app, PATH, cookie=cookie, raw=urlencode(fields).encode(),
                    content_type="application/x-www-form-urlencoded")

    assert call(app, PATH, method="GET")[0] == 303
    status, page = call(app, PATH, method="GET", cookie=cookie)
    assert status == 200 and "Brazos ejecutores" in page
    assert submit(action="enroll", project="app", csrf="wrong")[0] == 403
    status, enrolled = submit(action="enroll", project="app", csrf="csrf-alice")
    assert status == 200 and "Credencial nueva" in enrolled
    import re
    token = re.search(r"Credencial: <code>([^<]+)</code>", enrolled).group(1)
    status, page = call(app, PATH, method="GET", cookie=cookie)
    assert status == 200 and token not in page
    identifier = propose(world)
    assert submit(action="approve", job=identifier, csrf="csrf-alice")[0] == 303
    assert owner(world)[1]["jobs"][0]["state"] == "queued"
    assert submit(action="approve", job=identifier, csrf="csrf-alice", account="bob")[0] == 400
    assert call(app, PATH, cookie=cookie, raw=b"csrf=csrf-alice&action=enroll&project=x&project=y",
                content_type="application/x-www-form-urlencoded")[0] == 400


def test_w5c_preparation_manifest_and_targeted_claim(world):
    code, credential = owner(world, "enroll", capabilities=["code.prepare"], projects=["app"])
    assert code == 200
    args = {"request_key": "prepare-specific", "capability": "code.prepare", "project": "app",
            "task_id": "task-1", "prepare_digest": "a" * 64}
    code, result = owner(world, "propose", **args)
    assert code == 200
    target = result["job"]
    code, other = owner(world, "propose", request_key="other-job", capability="code.prepare", project="app")
    assert code == 200
    assert owner(world, "approve", job=other["job"])[0] == 200
    assert worker(world, credential, "claim", job_id=target) == (200, {"job": None})
    assert owner(world, "approve", job=target)[0] == 200
    assert owner(world, "propose", **{**args, "prepare_digest": "b" * 64})[0] == 409
    code, result = worker(world, credential, "claim", job_id=target)
    assert code == 200 and result["job"]["id"] == target
    assert result["job"]["spec"]["prepare_digest"] == "a" * 64
    assert result["job"]["spec"]["task_id"] == "task-1"


def test_w6_owner_policy_sealed_and_no_worker_can_authorize(world):
    import time
    from urllib.parse import urlencode
    from src.infinito3.remote_workers_page import PATH
    from src.infinito3.worker_policies import CAPABILITY
    app, _, _, owners = world
    status, cred = owner(world, "enroll", capabilities=[CAPABILITY], projects=["app"])
    assert status == 200
    now = int(time.time())
    spec = {"worker": cred["worker"], "project": "app", "trigger": "schedule",
            "client": None, "parent": None, "starts": now, "expires": now + 600,
            "interval": 60, "max_runs": 2}
    assert worker(world, cred, "create_policy", policy="daily", spec=spec)[0] == 409
    assert owner(world, "create_policy", who="bob", policy="daily", spec=spec)[0] == 409
    raw = urlencode({"action":"create_policy", "policy":"daily", "spec":json.dumps(spec),
                     "csrf":"csrf-alice"}).encode()
    assert call(app, PATH, cookie=owners["alice"][0], raw=raw,
                content_type="application/x-www-form-urlencoded")[0] == 303
    assert owner(world)[1]["policies"][0]["id"] == "daily"
    code, response = worker(world, cred, "claim")
    assert code == 200
    job = response["job"]
    assert job["spec"]["policy_id"] == "daily"
    assert job["spec"]["capability"] == CAPABILITY
    assert owner(world)[1]["policies"][0]["runs"] == 1
    assert owner(world, "revoke_policy", policy="daily")[0] == 200
    assert worker(world, cred, "heartbeat", job=job["id"], fence=job["fence"])[0] == 409
    assert owner(world)[1]["jobs"][0]["state"] == "uncertain"
    assert owner(world, who="bob")[1]["policies"] == []


def test_w7_learning_owner_only_feedback_and_sealed_recommendation(world):
    from urllib.parse import urlencode
    from src.infinito3.remote_workers_page import PATH
    app, accounts, _, owners = world
    credential = enroll(world)
    identifier = propose(world)
    assert owner(world, "approve", job=identifier)[0] == 200
    code, claim = worker(world, credential, "claim", job_id=identifier)
    assert code == 200
    assert worker(world, credential, "report", job=identifier, fence=claim["job"]["fence"],
                  outcome="completed", artifact="sha256:abc")[0] == 200
    assert owner(world, "feedback", job=identifier, reason="none", model="claude")[0] == 409
    assert owner(world, "verify", job=identifier, accepted=True)[0] == 200
    data = {"job":identifier, "reason":"none", "model":"claude", "cost_cents":12}
    assert worker(world, credential, "feedback", **data)[0] == 409
    assert worker(world, credential, "recommend", project="app", capability="code.prepare")[0] == 409
    assert owner(world, "feedback", who="bob", **data)[0] == 409
    raw = urlencode({"action":"feedback", "csrf":"csrf-alice", **data}).encode()
    assert call(app, PATH, cookie=owners["alice"][0], raw=raw,
                content_type="application/x-www-form-urlencoded")[0] == 303
    report = owner(world, "recommend", project="app", capability="code.prepare")[1]
    assert report["recommendation"] is None
    assert report["candidates"][0]["verified"] == 1
    assert report["model_observations"][0]["mean_attested_cost_cents"] == 12
    other = owner(world, "recommend", who="bob", project="app", capability="code.prepare")[1]
    assert other["model_observations"] == [] and other["candidates"] == []
    raw = urlencode({"action":"recommend", "csrf":"csrf-alice", "project":"app",
                     "capability":"code.prepare"}).encode()
    code, page = call(app, PATH, cookie=owners["alice"][0], raw=raw,
                      content_type="application/x-www-form-urlencoded")
    assert code == 200 and "mean_attested_cost_cents" in page
    blob = (accounts.memory_folder("alice") / "workers.sealed").read_bytes()
    assert b"claude" not in blob and b"cost_cents" not in blob


def w8_device(world, who="alice", client="device-client-1", device_id="device-id-1", register=True):
    from src.infinito3 import remote_device_api as devices
    _, accounts, grants, owners = world
    grants.add_client(client, json.dumps({"client_name":"Test device", "redirect_uris":["http://localhost/callback"]}))
    token = grants.issue("access", client_id=client, seconds=900, account=who,
                         key=owners[who][1], data={"scopes":[devices.SCOPE, devices.SCOPE+":note"]})
    if register:
        folder = accounts.memory_folder(who)
        registry = devices.read(folder, owners[who][1], who)
        registry["devices"][client] = {"device_id":device_id, "off":[]}
        devices._write(folder, owners[who][1], who, registry)
    return token


def w8_call(world, device_token, worker_token, action, **kwargs):
    from src.infinito3.remote_device_workers import PATH
    return call(world[0], PATH, token=device_token, worker_token=worker_token,
                data={"action":action, **kwargs})


def test_w8_dual_authorization_and_exact_device_job(world):
    from src.infinito3.remote_device_workers import CAPABILITY
    dev = w8_device(world)
    other_dev = w8_device(world, client="device-client-2", device_id="device-id-2")
    bob_dev = w8_device(world, who="bob", client="device-client-3")
    assert owner(world, "enroll_device", who="bob", device_client="device-client-1")[0] == 409
    assert owner(world, "enroll", capabilities=[CAPABILITY], projects=["app"])[0] == 409
    code, cred = owner(world, "enroll_device", device_client="device-client-1")
    assert code == 200 and cred["project"] == "device:" + cred["worker"]
    assert owner(world, "propose", request_key="invalid-project", capability=CAPABILITY, project="app")[0] == 409
    assert owner(world, "propose", request_key="auto-device", capability=CAPABILITY, project=cred["project"],
                 trigger="supervisor")[0] == 409
    code, proposed = owner(world, "propose", request_key="check-device", capability=CAPABILITY, project=cred["project"])
    assert code == 200
    job_id = proposed["job"]
    assert w8_call(world, dev, cred["token"], "claim", job_id=job_id) == (200, {"job":None})
    assert owner(world, "approve", job=job_id)[0] == 200
    assert w8_call(world, dev, None, "claim")[0] == 401
    assert w8_call(world, None, cred["token"], "claim")[0] == 401
    assert w8_call(world, other_dev, cred["token"], "claim")[0] == 401
    assert w8_call(world, bob_dev, cred["token"], "claim")[0] == 401
    assert worker(world, cred, "claim")[0] == 401
    assert w8_call(world, dev, cred["token"], "claim", account="bob")[0] == 409
    code, claimed = w8_call(world, dev, cred["token"], "claim", job_id=job_id)
    assert code == 200 and claimed["job"]["id"] == job_id
    fence = claimed["job"]["fence"]
    assert w8_call(world, dev, cred["token"], "report", job=job_id, fence=fence,
                   outcome="completed", artifact="arbitrary")[0] == 409
    assert w8_call(world, dev, cred["token"], "report", job=job_id, fence=fence,
                   outcome="completed")[1]["job"]["state"] == "review"
    assert w8_call(world, dev, cred["token"], "verify", job=job_id, accepted=True)[0] == 409
    assert owner(world, "verify", job=job_id, accepted=True)[1]["job"]["state"] == "succeeded"


def test_w8_device_revocation_disconnect_and_missing_registry(world):
    from src.infinito3.remote_device_workers import GRANT
    _, _, grants, _ = world
    dev = w8_device(world, register=False)
    assert owner(world, "enroll_device", device_client="device-client-1")[0] == 409
    dev = w8_device(world)
    code, cred = owner(world, "enroll_device", device_client="device-client-1")
    assert code == 200
    assert grants.find("access", cred["token"]) is None
    assert grants.find(api.GRANT, cred["token"]) is None
    assert owner(world, "revoke", worker=cred["worker"])[0] == 200
    assert grants.find(GRANT, cred["token"]) is None
    assert w8_call(world, dev, cred["token"], "claim")[0] == 401
    code, second = owner(world, "enroll_device", device_client="device-client-1")
    assert code == 200
    grants.drop_client("alice", "device-client-1")
    assert grants.find(GRANT, second["token"]) is None
    dev = w8_device(world)
    assert w8_call(world, dev, second["token"], "claim")[0] == 401


def test_w8_portable_client_against_authenticated_routes(world):
    from src.infinito3 import worker_device as d
    from src.infinito3 import worker_client as w
    dev = w8_device(world)
    code, cred = owner(world, "enroll_device", device_client="device-client-1")
    assert code == 200
    code, proposed = owner(world, "propose", request_key="portable", capability=d.CAPABILITY, project=cred["project"])
    assert code == 200
    job_id = proposed["job"]

    class Transport:
        def call(self, action, **args):
            code, response = w8_call(world, dev, cred["token"], action, **args)
            assert code == 200
            return response

    client = w.Client(Transport(), cred["worker"], d.CheckIn(cred["worker"], job_id))
    assert not client.once()
    assert owner(world, "approve", job=job_id)[0] == 200
    assert client.once()
    assert owner(world)[1]["jobs"][0]["state"] == "review"
