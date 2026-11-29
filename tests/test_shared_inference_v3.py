"""W9 deterministic tests: no GPU, network, paid provider or production data."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import time

import pytest

from src.infinito3.shared_inference import Broker, Config, Refused, strict_json


TOKENS = {name: char * 43 for name, char in [("alice","a"), ("bob","b"), ("carol","c")]}
MODEL = {"backend_model":"resident-model", "port":8080, "max_input_bytes":100,
         "max_output_tokens":32}


def config():
    return Config({"models":{"small": MODEL, "large":{**MODEL, "backend_model":"resident-large", "port":8081}},
                   "accounts":{name: {"token_sha256":hashlib.sha256(token.encode()).hexdigest(),
                                      "models":["small"] if name != "bob" else ["small","large"]}
                               for name, token in TOKENS.items()}})


def request(text="hello", alias="small", limit=8):
    return {"model":alias, "messages":[{"role":"system","content":"review"},
                                       {"role":"user","content":text}],
            "max_completion_tokens":limit}


def reply(text):
    return {"choices":[{"message":{"content":text}, "finish_reason":"stop"}],
            "usage":{"prompt_tokens":3, "completion_tokens":2},
            "private_backend_metadata":"must not be forwarded"}


def wait_for(fn):
    deadline = time.monotonic()+3
    while not fn() and time.monotonic()<deadline:
        time.sleep(.005)
    assert fn()


def test_auth_is_account_bound_and_catalogue_is_fixed():
    c = config()
    assert c.authenticate("Bearer "+TOKENS["alice"]) == "alice"
    for bad in ("", "Bearer "+"x"*43, "Bearer alice"):
        with pytest.raises(Refused) as err:
            c.authenticate(bad)
        assert err.value.status == 401
    with pytest.raises(Refused) as err:
        c.request("alice", request(alias="large"))
    assert err.value.status == 403
    alias, model, payload = c.request("bob", request(alias="large"))
    assert alias == "large" and model.port == 8081
    assert payload["model"] == "resident-large"
    assert payload["max_tokens"] == 8 and payload["stream"] is False


@pytest.mark.parametrize("extra", [
    {"stream":True}, {"tools":[]}, {"user":"bob"}, {"base_url":"http://elsewhere"},
    {"cache_id":"other-tenant"}, {"reasoning_effort":"high"},
    {"max_completion_tokens":True}, {"max_completion_tokens":33},
    {"messages":[{"role":"assistant","content":"x"}]},
    {"messages":[{"role":"user","content":"x","name":"other"}]},
    {"messages":[{"role":"user","content":"x"*101}]},
])
def test_reject_unbounded_or_unauthorized_request(extra):
    with pytest.raises(Refused):
        config().request("alice", {**request(), **extra})


def test_config_and_json_fail_closed():
    with pytest.raises(ValueError):
        strict_json('{"model":"small","model":"large"}')
    with pytest.raises(ValueError):
        strict_json('{"value":NaN}')
    with pytest.raises(ValueError):
        Config({"models":{"small":{**MODEL,"port":"8080"}}, "accounts":{}})
    digest = hashlib.sha256(TOKENS["alice"].encode()).hexdigest()
    entry = {"token_sha256":digest, "models":["small"]}
    with pytest.raises(ValueError):
        Config({"models":{"small":MODEL}, "accounts":{"alice":entry, "bob":entry}})


def test_fifo_serial_inference_distinct_context_and_one_outstanding_per_account(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    calls = []
    lock = threading.Lock()
    active = 0

    def backend(model, body):
        nonlocal active
        text = body["messages"][-1]["content"]
        with lock:
            active += 1
            assert active == 1
            calls.append(text)
        try:
            if text == "alice-private":
                entered.set()
                assert release.wait(3)
            return reply(text)
        finally:
            with lock:
                active -= 1

    broker = Broker(config(), tmp_path, backend=backend)
    with ThreadPoolExecutor(max_workers=3) as pool:
        a = pool.submit(broker.complete, "alice", request("alice-private"))
        try:
            assert entered.wait(3)
            b = pool.submit(broker.complete, "bob", request("bob-private"))
            wait_for(lambda: broker.stats()["queued"] == 1)
            c = pool.submit(broker.complete, "carol", request("carol-private"))
            wait_for(lambda: broker.stats()["queued"] == 2)
            with pytest.raises(Refused) as err:
                broker.complete("alice", request("another"))
            assert err.value.status == 429
        finally:
            release.set()
        outputs = [f.result(timeout=3) for f in (a,b,c)]
    assert calls == ["alice-private","bob-private","carol-private"]
    assert [r["choices"][0]["message"]["content"] for r in outputs] == calls
    assert all("private_backend_metadata" not in r for r in outputs)
    assert not broker.marker.exists()
    assert broker.stats()["completed"] == 3


def test_queue_timeout_never_dispatches_waiting_request(tmp_path):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def backend(model, body):
        calls.append(body["messages"][-1]["content"])
        entered.set()
        assert release.wait(3)
        return reply("done")
    broker = Broker(config(), tmp_path, backend=backend, wait_seconds=.1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        a = pool.submit(broker.complete, "alice", request("first"))
        try:
            assert entered.wait(2)
            with pytest.raises(Refused) as err:
                broker.complete("bob", request("second"))
            assert err.value.status == 429
            assert err.value.code == "queue_timeout_before_dispatch"
            assert calls == ["first"]
        finally:
            release.set()
        assert a.result(timeout=3)["model"] == "small"
    assert broker.stats()["queued"] == 0
    assert broker.complete("bob", request("third"))["model"] == "small"


def test_uncertain_backend_blocks_restart_and_no_replay(tmp_path):
    calls = []
    def fail(model, body):
        calls.append(1)
        raise TimeoutError("internal private provider error")
    broker = Broker(config(), tmp_path, backend=fail)
    with pytest.raises(Refused) as err:
        broker.complete("alice", request("private prompt"))
    assert err.value.status == 502 and str(err.value) == "backend_outcome_uncertain"
    assert broker.marker.exists()
    assert b"private prompt" not in broker.marker.read_bytes()
    with pytest.raises(Refused) as err:
        broker.complete("bob", request())
    assert err.value.status == 503
    restarted = Broker(config(), tmp_path, backend=fail)
    assert restarted.blocked
    with pytest.raises(Refused):
        restarted.complete("alice", request())
    assert calls == [1]


def test_response_exceeding_budget_blocks_lane(tmp_path):
    def backend(model, body):
        return {**reply("x"), "usage":{"prompt_tokens":3,"completion_tokens":9}}
    broker = Broker(config(), tmp_path, backend=backend)
    with pytest.raises(Refused) as err:
        broker.complete("alice", request(limit=8))
    assert err.value.status == 502
    assert broker.stats()["blocked"]


def test_preexisting_marker_no_dispatch(tmp_path):
    (tmp_path/"inference-active").write_text("unresolved")
    broker = Broker(config(), tmp_path, backend=lambda *a: pytest.fail("must not dispatch"))
    assert broker.stats()["blocked"]
    with pytest.raises(Refused) as err:
        broker.complete("alice", request())
    assert err.value.status == 503


def test_local_backend_uses_fixed_loopback_and_no_tenant_credentials(monkeypatch):
    import json
    from src.infinito3 import shared_inference as shared
    captured = {}
    class Response:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self, size):
            assert size == shared.MAX_REPLY+1
            return json.dumps(reply("done")).encode()
    class Opener:
        def open(self, req, timeout):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data)
            return Response()
    def opener(*handlers):
        assert any(isinstance(h, shared.NoRedirect) for h in handlers)
        assert any(isinstance(h, shared.urllib.request.ProxyHandler) and not h.proxies for h in handlers)
        return Opener()
    monkeypatch.setattr(shared.urllib.request, "build_opener", opener)
    _, model, body = config().request("bob", request(alias="large"))
    assert shared.local_inference(model, body)["choices"][0]["message"]["content"] == "done"
    assert captured["url"] == "http://127.0.0.1:8081/v1/chat/completions"
    assert "Authorization" not in captured["headers"]
    assert captured["body"]["model"] == "resident-large"
    assert shared.NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.test") is None


def test_http_auth_isolation_and_existing_cognitive_provider_contract(tmp_path):
    pytest.importorskip("starlette")
    pytest.importorskip("anyio")
    import asyncio
    import json
    from src.infinito3.shared_inference_http import app_for
    from cognition.providers import OpenAICompatible, ProviderError

    calls = []
    def backend(model, body):
        calls.append(body["messages"][-1]["content"])
        return reply("result:" + calls[-1])
    app = app_for(Broker(config(), tmp_path, backend=backend))

    def post_http(token, payload, *, raw=None):
        received = False
        events = []
        body = raw if raw is not None else json.dumps(payload).encode()
        async def receive():
            nonlocal received
            if received:
                return {"type":"http.disconnect"}
            received = True
            return {"type":"http.request", "body":body, "more_body":False}
        async def send(message):
            events.append(message)
        scope = {"type":"http", "asgi":{"version":"3.0"}, "http_version":"1.1",
                 "scheme":"https", "method":"POST", "path":"/v1/chat/completions",
                 "raw_path":b"/v1/chat/completions", "query_string":b"", "root_path":"",
                 "headers":[(b"content-type", b"application/json"),
                            (b"authorization", ("Bearer "+token).encode())],
                 "client":("127.0.0.1",12345), "server":("example.test",443)}
        asyncio.run(app(scope, receive, send))
        status = next(e["status"] for e in events if e["type"] == "http.response.start")
        response = json.loads(b"".join(e.get("body",b"") for e in events if e["type"] == "http.response.body"))
        return status, response

    assert post_http("x"*43, request())[0] == 401
    assert post_http(TOKENS["alice"], request(alias="large"))[0] == 403
    assert post_http(TOKENS["alice"], {}, raw=b'{"model":"small","model":"large"}')[0] == 400
    assert not calls

    def cognitive_post(url, headers, body, **kwargs):
        assert url == "https://gateway.example/v1/chat/completions"
        status, data = post_http(headers["Authorization"][7:], body)
        if status != 200:
            raise ProviderError(f"http_{status}")
        return data
    provider = OpenAICompatible("small", env={"SHARED_KEY":TOKENS["alice"]},
                                base_url="https://gateway.example/v1", key_name="SHARED_KEY", post=cognitive_post)
    response = provider.complete("system", "alice-only", 8)
    assert response.text == "result:alice-only" and response.finished
    assert response.usage.input == 3 and response.usage.output == 2
    status, data = post_http(TOKENS["bob"], request("bob-only"))
    assert status == 200 and data["choices"][0]["message"]["content"] == "result:bob-only"
    assert calls == ["alice-only", "bob-only"]


def test_single_server_instance_and_private_directory(tmp_path):
    import os
    if os.name != "posix":
        pytest.skip("POSIX service")
    from src.infinito3.shared_inference_http import single_instance
    folder = tmp_path / "state"
    with single_instance(folder):
        with pytest.raises(OSError):
            with single_instance(folder):
                pytest.fail("duplicate service")
    with single_instance(folder):
        assert folder.stat().st_mode & 0o077 == 0
    folder.chmod(0o755)
    with pytest.raises(ValueError):
        with single_instance(folder):
            pytest.fail("public state directory")
