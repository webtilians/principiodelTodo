"""W10 tests: quota entitlements, durable accounting and tenant isolation.

No provider, payment, GPU or production calls.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import threading

import pytest

from src.infinito3.shared_inference import Broker, Config, Refused
from src.infinito3.shared_inference_quota import Ledger, Quotas


TOKENS = {"alice": "a"*43, "bob": "b"*43}


def limits(**changes):
    return {"minute_requests": 10, "daily_requests": 20,
            "monthly_input_bytes": 1000, "monthly_output_tokens": 100,
            "monthly_budget_micros": 1000000, **changes}


def configuration(*, individual=None, global_limits=None, rates=None):
    return {"models": {"small": {"backend_model": "resident", "port":8080,
                                 "max_input_bytes":100, "max_output_tokens":32}},
            "accounts": {account: {"token_sha256":hashlib.sha256(token.encode()).hexdigest(),
                                   "models":["small"]} for account,token in TOKENS.items()},
            "quotas": {"plans":{"pilot": individual or limits()},
                       "assignments":{"alice":"pilot","bob":"pilot"},
                       "global":global_limits or limits(),
                       "estimates":{"small":rates or {"input_micros_per_kib":1024,
                                                       "output_micros_per_1000_tokens":1000}}}}


def request(text="hello", output=8):
    return {"model":"small","messages":[{"role":"user","content":text}],
            "max_completion_tokens":output}


def response(text="ok"):
    return {"choices":[{"message":{"content":text},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":3,"completion_tokens":2}}


def check_refusal(call, code, status=429):
    with pytest.raises(Refused) as failure:
        call()
    assert failure.value.status == status
    assert failure.value.code == code


def test_tenant_denial_does_not_block_other_tenant_and_persists(tmp_path):
    config = Config(configuration(individual=limits(daily_requests=1)))
    calls = []
    def backend(model, body):
        calls.append(body["messages"][0]["content"])
        return response()
    broker = Broker(config, tmp_path, backend=backend)
    assert broker.complete("alice", request("alpha"))["usage"]["completion_tokens"] == 2
    check_refusal(lambda: broker.complete("alice", request()), "account_quota")
    assert not broker.blocked and not broker.marker.exists()
    broker.complete("bob", request("beta"))
    assert calls == ["alpha", "beta"]
    fresh = Broker(config, tmp_path, backend=backend)
    check_refusal(lambda: fresh.complete("alice", request()), "account_quota")
    a, b = [fresh.ledger.usage(x)["used"] for x in TOKENS]
    assert a["monthly_requests"] == b["monthly_requests"] == 1
    assert a["monthly_input_bytes"] == 5
    assert b["monthly_input_bytes"] == 4
    assert a["monthly_output_tokens"] == 8
    assert a["reported_output_tokens"] == 2
    assert a["monthly_budget_micros"] == 13


def test_global_quota_prevents_dispatch_across_tenants(tmp_path):
    config = Config(configuration(global_limits=limits(monthly_output_tokens=10)))
    calls = []
    broker = Broker(config, tmp_path, backend=lambda *a: calls.append(1) or response())
    broker.complete("alice", request(output=8))
    check_refusal(lambda: broker.complete("bob", request(output=8)), "global_quota")
    assert len(calls) == 1 and not broker.blocked
    assert broker.ledger.usage("bob")["used"]["monthly_requests"] == 0
    assert broker.ledger.usage(None)["used"]["monthly_output_tokens"] == 8


@pytest.mark.parametrize("cap,amount", [
    ("minute_requests",0),("daily_requests",0),("monthly_input_bytes",4),
    ("monthly_output_tokens",7),("monthly_budget_micros",12)])
def test_each_limit_is_enforced_before_inference(tmp_path, cap, amount):
    config = Config(configuration(individual=limits(**{cap:amount})))
    broker = Broker(config, tmp_path, backend=lambda *a: pytest.fail("must not dispatch"))
    check_refusal(lambda: broker.complete("alice",request()), "account_quota")
    assert not broker.marker.exists()
    assert broker.ledger.usage("alice")["used"]["monthly_requests"] == 0


def test_uncertain_reservation_retained_across_restart_and_reconciliation(tmp_path):
    config = Config(configuration(individual=limits(daily_requests=1)))
    def fail(*args):
        raise TimeoutError("unknown backend outcome")
    broker = Broker(config,tmp_path,backend=fail)
    check_refusal(lambda: broker.complete("alice",request()),"backend_outcome_uncertain",502)
    assert broker.marker.exists() and broker.ledger.unresolved()
    assert broker.ledger.usage("alice")["used"]["monthly_output_tokens"] == 8
    # Missing marker cannot bypass an unresolved accounting reservation.
    broker.marker.unlink()
    restarted = Broker(config,tmp_path,backend=lambda *a: response())
    assert restarted.blocked
    check_refusal(lambda: restarted.complete("bob",request()),"reconciliation_required",503)
    assert restarted.ledger.reconcile() == 1
    fresh = Broker(config,tmp_path,backend=lambda *a: response())
    check_refusal(lambda: fresh.complete("alice",request()),"account_quota")
    assert fresh.ledger.usage("alice")["used"]["unresolved_or_unknown"] == 1
    fresh.complete("bob",request())


def test_clock_regression_and_utc_resets(tmp_path):
    now = [int(datetime(2026,11,30,23,59,30,tzinfo=timezone.utc).timestamp())]
    config = Config(configuration(individual=limits(minute_requests=1,daily_requests=1,monthly_output_tokens=8)))
    ledger = Ledger(tmp_path, config.quotas, clock=lambda: now[0])
    rid = ledger.reserve("alice","small",5,8)
    ledger.settle(rid,{"prompt_tokens":3,"completion_tokens":2})
    now[0] += 40  # midnight, but still within the rolling minute
    check_refusal(lambda: ledger.reserve("alice","small",5,8),"account_quota")
    now[0] += 21
    assert ledger.usage("alice")["used"]["monthly_requests"] == 0
    assert ledger.reserve("alice","small",5,8)
    now[0] -= 120
    check_refusal(lambda: ledger.reserve("bob","small",5,8),"clock_regression",503)


def test_atomic_global_reservations_across_connections(tmp_path):
    config = Config(configuration(global_limits=limits(daily_requests=1)))
    ledger = Ledger(tmp_path,config.quotas,clock=lambda: 1795960000)
    barrier = threading.Barrier(2)
    def reserve(account):
        barrier.wait(timeout=3)
        try:
            return ledger.reserve(account,"small",5,8)
        except Refused as e:
            return e.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, TOKENS))
    assert results.count("global_quota") == 1
    assert ledger.usage(None)["used"]["monthly_requests"] == 1


def test_plan_change_does_not_reset_prior_consumption(tmp_path):
    c = Config(configuration())
    ledger = Ledger(tmp_path,c.quotas)
    ledger.settle(ledger.reserve("alice","small",5,8),{"prompt_tokens":3,"completion_tokens":2})
    data = configuration(individual=limits(daily_requests=1))
    data["quotas"]["plans"]["changed"] = data["quotas"]["plans"].pop("pilot")
    data["quotas"]["assignments"] = dict.fromkeys(TOKENS,"changed")
    changed = Ledger(tmp_path,Config(data).quotas)
    check_refusal(lambda: changed.reserve("alice","small",5,8),"account_quota")
    assert changed.usage("alice")["plan"] == "changed"


def test_strict_operator_configuration():
    data = configuration()
    del data["quotas"]["assignments"]["bob"]
    with pytest.raises(ValueError):
        Config(data)
    data = configuration()
    data["quotas"]["plans"]["pilot"]["minute_requests"] = True
    with pytest.raises(ValueError):
        Config(data)
    data = configuration()
    data["quotas"]["estimates"] = {}
    with pytest.raises(ValueError):
        Config(data)


def test_own_usage_route_never_accepts_another_account(tmp_path):
    pytest.importorskip("starlette")
    pytest.importorskip("anyio")
    import asyncio
    import json
    from src.infinito3.shared_inference_http import app_for
    broker = Broker(Config(configuration()),tmp_path,backend=lambda *a:response())
    broker.complete("alice",request())
    app = app_for(broker)

    def get(token):
        events = []
        async def receive():
            return {"type":"http.request","body":b"","more_body":False}
        async def send(message):
            events.append(message)
        scope = {"type":"http","asgi":{"version":"3.0"},"http_version":"1.1",
                 "scheme":"https","method":"GET","path":"/v1/infinito/usage",
                 "raw_path":b"/v1/infinito/usage","query_string":b"account=alice",
                 "root_path":"","headers":[(b"authorization",("Bearer "+token).encode())],
                 "client":("127.0.0.1",12345),"server":("example.test",443)}
        asyncio.run(app(scope,receive,send))
        code = next(e["status"] for e in events if e["type"]=="http.response.start")
        body = json.loads(b"".join(e.get("body",b"") for e in events if e["type"]=="http.response.body"))
        return code,body
    assert get("x"*43)[0] == 401
    assert get(TOKENS["alice"])[1]["used"]["monthly_requests"] == 1
    code,body = get(TOKENS["bob"])
    assert code == 200 and body["used"]["monthly_requests"] == 0
    assert body["estimated_only"]
    assert "global" not in body
