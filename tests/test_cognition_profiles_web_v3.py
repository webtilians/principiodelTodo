"""The cognitive engine's profile, chosen on the memory page (src/infinito3/remote_cognition_profile.py) and brought
in, confirmed and told back by the engine's PC (cognition/profiles.py and cognition/__main__.py).

What is tested: the page keeps a versioned request and never an address, a variable name or a key; a save over a newer
version is refused; the engine turns each provider into its vetted endpoint on the PC and validates it like any other
profile; it applies a request only when the person confirms it there, which revokes the consent to spend; it tells the
page what it applied and how it stands; and the whole way over MCP and the page.
"""
import json
import re

import pytest

from cognition import config as settings
from cognition import profiles
from src.infinito3 import remote_apps, remote_cognition
from src.infinito3 import remote_cognition_profile as page
from src.infinito3.remote_cognition import Refused

KEY = bytes(range(32))
T = page.TEXT["es"]


def policy(**changes):
    found = json.loads(json.dumps(page.DEFAULT_POLICY))
    found.update(changes)
    return found


def cloud(provider="deepseek", payment="byok", **route):
    found = policy(mode="cloud", payment=payment, monthly_limit_eur=5 if payment == "byok" else 0)
    for role in page.ROLES:
        found["routes"][role] = [{"provider": provider, "model": "deepseek-chat", "price_in": 0.3, "price_out": 1.2,
                                  "max_input_chars": 200000, "max_output": 8000, "timeout": 300, **route}]
    return found


def change(folder, action):
    return remote_cognition.change(folder, KEY, "ana", action)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "accounts" / "ana"


# --- the catalogue and the policy --------------------------------------------------------------------------------------

def test_the_page_and_the_engine_know_the_same_providers():
    assert set(page.CATALOG) == set(profiles.CATALOG)
    for name, (_, here) in page.CATALOG.items():
        assert profiles.is_local({**profiles.CATALOG[name], "model": "m"}) == here, name


def test_the_usual_local_policy_is_valid_and_a_cloud_one_too():
    assert page.validate(page.DEFAULT_POLICY)["mode"] == "local"
    assert page.validate(None) is None  # the usual configuration, without a profile
    kept = page.validate(cloud())
    assert kept["routes"]["supervisor"][0]["provider"] == "deepseek" and "night_hours" in kept


@pytest.mark.parametrize("broken, code", [
    (policy(mode="space"), "mode"), (policy(payment="managed"), "payment"),
    (policy(monthly_limit_eur=3), "free_limit"), (policy(payment="byok"), "local_free"),
    (policy(frequency="weekly"), "frequency"), (policy(night_hours=[8, 4]), "night"),
    (policy(fallback=True), "shape"), (cloud(provider="mistral"), "provider"),
    (cloud(model="deep seek"), "model"), (cloud(price_in=-1), "price"),
    (cloud(payment="free"), "free_price"), (cloud(max_output=0), "limit"), (cloud(reasoning_effort="huge"), "effort"),
    (dict(cloud(price_in=0, price_out=0), mode="local", payment="free", monthly_limit_eur=0), "local_mode"),
    (dict(policy(), mode="cloud", payment="byok", monthly_limit_eur=5), "cloud_mode"),
    (dict(policy(), mode="hybrid"), "hybrid_mode"),
])
def test_what_the_page_refuses(broken, code):
    with pytest.raises(Refused) as refused:
        page.validate(broken)
    assert str(refused.value) == code and page.error_text(T, refused.value) == T["profile_errors"][code]


@pytest.mark.parametrize("field, value", [
    ("base_url", "https://evil.example/v1"), ("key_name", "AWS_SECRET_ACCESS_KEY"), ("api_key", "sk-1234567890"),
])
def test_a_route_never_carries_an_address_a_variable_or_a_key(field, value):
    with pytest.raises(Refused, match="shape"):
        page.validate(cloud(**{field: value}))
    two = cloud()
    two["routes"]["observer"].append(dict(two["routes"]["observer"][0]))
    with pytest.raises(Refused, match="shape"):
        page.validate(two)  # one route per role: no hidden fallback


def test_a_local_model_has_no_price():
    local = policy()
    local["routes"]["observer"][0]["price_in"] = 1
    with pytest.raises(Refused, match="local_price"):
        page.validate(local)


# --- the request, versioned ---------------------------------------------------------------------------------------------

def test_each_save_is_a_new_version_and_a_save_over_a_newer_one_is_refused(folder):
    assert change(folder, lambda data: page.request(data, page.DEFAULT_POLICY, 0)) == 1
    assert change(folder, lambda data: page.request(data, cloud(), 1)) == 2
    with pytest.raises(Refused, match="stale"):
        change(folder, lambda data: page.request(data, page.DEFAULT_POLICY, 1))  # another tab saved in between
    with pytest.raises(Refused, match="mode"):
        change(folder, lambda data: page.request(data, policy(mode="x"), 2))
    asked = json.loads(page.for_engine(remote_cognition.read(folder, KEY, "ana")))
    assert asked["version"] == 2 and asked["policy"]["mode"] == "cloud"
    assert change(folder, lambda data: page.request(data, None, 2)) == 3  # back to the usual configuration
    assert json.loads(page.for_engine(remote_cognition.read(folder, KEY, "ana")))["policy"] is None
    assert b"deepseek" not in (folder / remote_cognition.FILE).read_bytes()  # sealed with the reviews
    assert remote_cognition.read(folder, KEY, "ana")["reviews"] == []


def test_nothing_asked_yet_is_version_zero(folder):
    assert json.loads(page.for_engine(remote_cognition.read(folder, KEY, "ana"))) == {
        "version": 0, "policy": None, "at": None}


def report_state(**changes):
    found = {"applied_version": 1, "status": "applied", "mode": "local", "payment": "free", "frequency": "night",
             "authorized": False, "paused": True, "spent_today_eur": 0.0, "cap_today_eur": 1.0,
             "spent_month_eur": 0.0, "monthly_limit_eur": 0}
    found.update(changes)
    return found


def test_the_engine_tells_what_it_applied_and_cannot_ask_for_anything(folder):
    change(folder, lambda data: page.request(data, page.DEFAULT_POLICY, 0))
    said = change(folder, lambda data: page.report(data, "INFINITO Motor cognitivo", report_state()))
    assert json.loads(said) == {"requested_version": 1}
    for broken, words in ((report_state(applied_version=2), "not a version"), (report_state(authorized="yes"),
                                                                                "true or false"),
                          (report_state(mode="cosmos"), "mode is"), (report_state(status="won"), "status"),
                          (report_state(reason="mi contraseña es limonero-secreto-77"), "secret")):
        with pytest.raises(Refused, match=words):
            change(folder, lambda data: page.report(data, "x", broken))
    told = page.state(remote_cognition.read(folder, KEY, "ana"))["report"]
    assert told["applied_version"] == 1 and told["paused"] is True and told["by"] == "INFINITO Motor cognitivo"


# --- the form and the page -------------------------------------------------------------------------------------------------

def test_the_form_gives_the_four_roles_one_model_and_lets_one_role_differ():
    form = {"mode": "hybrid", "payment": "byok", "monthly_limit_eur": "4,5", "frequency": "night", "night_from": "3",
            "night_until": "7", "provider": "ollama", "model": "qwen3.8-motor", "price_in": "", "price_out": "",
            "max_input_chars": "110000", "max_output": "12000", "timeout": "900",
            "supervisor_provider": "anthropic", "supervisor_model": "claude-opus-5-5", "supervisor_price_in": "15",
            "supervisor_price_out": "75"}
    kept = page.validate(page.from_form(form))
    assert kept["monthly_limit_eur"] == 4.5 and kept["night_hours"] == [3, 7]
    assert kept["routes"]["observer"][0]["provider"] == "ollama"
    assert kept["routes"]["supervisor"][0] == {"provider": "anthropic", "model": "claude-opus-5-5", "price_in": 15,
                                               "price_out": 75, "max_input_chars": 110000, "max_output": 12000,
                                               "timeout": 900}
    assert page.from_form({"what": "legacy"}) is None


def test_the_page_shows_what_the_pc_uses_and_what_waits_for_it(folder):
    data = remote_cognition.read(folder, KEY, "ana")
    first = page.body(T, data, "c", lambda **f: "".join(f'<input name="{k}" value="{v}">' for k, v in f.items()))
    assert T["profile_no_report"] in first and T["profile_none_asked"] in first and 'value="0"' in first
    change(folder, lambda data: page.request(data, page.DEFAULT_POLICY, 0))
    change(folder, lambda data: page.report(data, "PC", report_state(applied_version=None, mode="legacy",
                                                                      reason="<b>x</b>")))
    shown = page.body(T, remote_cognition.read(folder, KEY, "ana"), "c", lambda **f: "")
    assert "Tu PC aún no ha confirmado la versión 1" in shown and T["profile_legacy_used"] in shown
    assert "Puede gastar: no" in shown and "En pausa." in shown
    change(folder, lambda data: page.report(data, "PC", report_state(status="declined", declined_version=1,
                                                                      applied_version=None, reason="<b>sin GPU</b>")))
    declined = page.body(T, remote_cognition.read(folder, KEY, "ana"), "c", lambda **f: "")
    assert "Tu PC rechazó la versión 1: &lt;b&gt;sin GPU&lt;/b&gt;" in declined and "aún no ha confirmado" not in declined
    change(folder, lambda data: page.report(data, "PC", report_state(applied_version=1)))
    applied = page.body(T, remote_cognition.read(folder, KEY, "ana"), "c", lambda **f: "")
    assert "Usa la versión 1 de esta página" in applied and "aún no ha confirmado" not in applied


# --- the engine's PC ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("asked", [page.DEFAULT_POLICY, cloud(), cloud(provider="anthropic", model="claude-sonnet-5-5"),
                                   cloud(provider="gemini", payment="free", model="gemini-3-flash", price_in=0,
                                         price_out=0)])
def test_the_engine_turns_each_provider_into_its_vetted_endpoint(asked):
    kept = page.validate(asked)
    profile = profiles.from_policy(kept)  # validated with the engine's own rules
    route = profile["routes"]["supervisor"][0]
    where = profiles.CATALOG[kept["routes"]["supervisor"][0]["provider"]]
    assert {key: route[key] for key in where} == where
    if kept["payment"] == "free" and not profiles.is_local(route):
        assert route["free_only"] is True
    with pytest.raises(ValueError):
        profiles.from_policy({**kept, "routes": {**kept["routes"], "observer": [{"provider": "nowhere"}]}})


class FakeInfinito:
    def __init__(self, asked):
        self.asked, self.told = asked, []

    def __call__(self, tool, **arguments):
        if tool == "cognition_profile":
            return json.dumps(self.asked)
        if tool == "cognition_profile_report":
            self.told.append(arguments["state"])
            return json.dumps({"requested_version": self.asked["version"]})
        raise AssertionError(tool)


@pytest.fixture
def engine_home(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITO_COGNITION_HOME", str(tmp_path))
    return tmp_path


def test_the_pc_shows_applies_or_declines_what_the_page_asks(engine_home, monkeypatch, capsys):
    from cognition.__main__ import main
    from cognition.infinito import Infinito

    fake = FakeInfinito({"version": 2, "policy": page.validate(cloud()), "at": "2026-11-29T15:00:00+00:00"})
    monkeypatch.setattr(Infinito, "call", lambda self, tool, **arguments: fake(tool, **arguments))
    assert main(["pause"]) == 0
    assert main(["profile", "pull"]) == 0
    out = capsys.readouterr().out
    assert "pide la versión 2" in out and "api.deepseek.com" in out and "--apply" in out
    assert settings.load(engine_home).get("execution_profile") is None  # seeing it changes nothing
    assert main(["profile", "pull", "--apply"]) == 0
    saved = settings.load(engine_home)
    assert saved["execution_profile"]["mode"] == "cloud" and saved["profile_source"]["version"] == 2
    assert not profiles.authorized(saved)  # consent to spend is given here, afterwards
    assert fake.told[-1]["applied_version"] == 2 and fake.told[-1]["authorized"] is False
    assert fake.told[-1]["paused"] is True and set(fake.told[-1]) >= {"spent_today_eur", "cap_today_eur"}
    assert "api.deepseek.com" not in json.dumps(fake.told) and "DEEPSEEK" not in json.dumps(fake.told)
    assert main(["authorize"]) == 0 and fake.told[-1]["authorized"] is True
    fake.asked = {"version": 3, "policy": dict(page.validate(cloud()), mode="hybrid"), "at": None}
    assert main(["profile", "pull", "--apply"]) == 2  # hybrid with no local route: not usable here
    assert fake.told[-1]["status"] == "declined" and fake.told[-1]["declined_version"] == 3
    assert settings.load(engine_home)["profile_source"]["version"] == 2
    assert main(["profile", "pull", "--decline", "--why", "prefiero esperar"]) == 0
    assert fake.told[-1]["reason"] == "prefiero esperar"


def test_each_tick_tells_the_page_and_a_new_request_is_offered_once(engine_home, monkeypatch):
    from cognition import __main__ as cli
    from cognition.infinito import Infinito

    fake = FakeInfinito({"version": 1, "policy": None, "at": None})
    monkeypatch.setattr(Infinito, "call", lambda self, tool, **arguments: fake(tool, **arguments))
    offered = []
    monkeypatch.setattr(cli, "toast", lambda *args: offered.append(args) or True)
    settings.save_override(engine_home, "notify", True)
    (engine_home / "PAUSED").write_text("2026-11-29", encoding="utf-8")  # a paused engine still tells the page
    for _ in range(2):
        assert cli.main(["tick"]) in (None, 0)
    assert len(fake.told) == 2 and fake.told[0]["mode"] == "legacy" and fake.told[0]["applied_version"] is None
    assert len(offered) == 1 and "versión 1" in offered[0][1]


def test_a_pc_without_session_or_a_server_without_the_tool_just_carries_on(engine_home, capsys):
    from cognition.__main__ import _report, main

    assert _report(engine_home, settings.load(engine_home)) is None  # not signed in: nothing told, no error
    assert main(["profile", "pull"]) == 2 and "No se pudo leer" in capsys.readouterr().out


# --- levels, and the whole way ------------------------------------------------------------------------------------------------

def test_a_read_only_engine_may_read_the_request_but_not_tell():
    assert remote_apps.allowed("read", "cognition_profile")
    assert not remote_apps.allowed("read", "cognition_profile_report")
    assert remote_apps.allowed("add", "cognition_profile_report")


def test_the_person_asks_on_the_page_and_the_engine_reads_it_and_tells_back(server):  # noqa: F811
    from tests.test_remote_accounts_v3 import app_session
    from tests.test_remote_memory_page_v3 import browser, csrf_of, enter

    base, _, _ = server
    (nothing,), _, _ = app_session(base, [("cognition_profile", {})], mode="signup", name="iris")
    assert json.loads(nothing)["version"] == 0
    with browser() as client:
        enter(client, base, "iris")
        assert "Elegir cómo trabaja" in client.get(f"{base}/memory", params={"view": "cognition"}).text
        form_page = client.get(f"{base}/memory", params={"view": "cognition_profile"})
        assert "Cómo trabaja tu motor cognitivo" in form_page.text and "Tu PC aún no ha contado" in form_page.text
        fields = {"action": "cognition_profile_save", "csrf": csrf_of(form_page), "version": "0", "mode": "cloud",
                  "payment": "byok", "monthly_limit_eur": "5", "frequency": "daily", "provider": "deepseek",
                  "model": "deepseek-chat", "price_in": "0.3", "price_out": "1.2", "max_input_chars": "200000",
                  "max_output": "8000", "timeout": "300"}
        saved = client.post(f"{base}/memory", data=fields)
        assert "Guardado como versión 1" in saved.text and "aún no ha confirmado la versión 1" in saved.text
        stale = client.post(f"{base}/memory", data=fields)  # the same form again, made from version 0
        assert stale.status_code == 409 and "llegó otra versión" in stale.text
        wrong = client.post(f"{base}/memory", data={**fields, "version": "1", "model": "deep seek"})
        assert wrong.status_code == 400 and "nombre del modelo" in wrong.text and 'value="deep seek"' in wrong.text
        forged = client.post(f"{base}/memory", data={**fields, "version": "1", "csrf": "not-it"})
        assert forged.status_code == 403
    steps = [("cognition_profile", {}), ("cognition_profile_report", {"state": report_state(
        mode="cloud", payment="byok", frequency="daily", authorized=True, paused=False, spent_today_eur=0.12)})]
    (asked, told), _, _ = app_session(base, steps, name="iris")
    assert json.loads(asked)["policy"]["routes"]["observer"][0]["model"] == "deepseek-chat"
    assert json.loads(told) == {"requested_version": 1}
    with browser() as client:
        enter(client, base, "iris")
        now = client.get(f"{base}/memory", params={"view": "cognition_profile"}).text
        assert "Usa la versión 1 de esta página" in now and "Puede gastar: sí" in now and "0.120" in now
        assert not re.search(r"api\.deepseek\.com|DEEPSEEK_API_KEY", now)



def test_the_person_chooses_cards_and_the_engine_reads_them(server):  # noqa: F811
    from tests.test_remote_accounts_v3 import app_session
    from tests.test_remote_memory_page_v3 import browser, csrf_of, enter

    base, _, _ = server
    app_session(base, [("cognition_profile", {})], mode="signup", name="nora")
    with browser() as client:
        enter(client, base, "nora")
        form_page = client.get(f"{base}/memory", params={"view": "cognition_profile"})
        policy = form_page.headers["content-security-policy"]
        nonce = re.search(r"script-src 'nonce-([^']+)'", policy).group(1)
        assert f'<script nonce="{nonce}">' in form_page.text and "Qué te da cada saldo" in form_page.text
        fields = {"action": "cognition_profile_save", "csrf": csrf_of(form_page), "version": "0",
                  "supervisor_choice": "astra", "investigator_choice": "sol",
                  "observer_choice": "local", "baseline_choice": "observer", "frequency": "daily",
                  "monthly_limit_eur": "12"}
        saved = client.post(f"{base}/memory", data=fields)
        assert "Guardado como versión 1" in saved.text
        assert 'name="observer_choice" value="local" checked' in saved.text
        again = client.get(f"{base}/memory", params={"view": "cognition_profile"})
        assert re.search(r"script-src 'nonce-([^']+)'", again.headers["content-security-policy"]).group(1) != nonce
    (asked,), _, _ = app_session(base, [("cognition_profile", {})], name="nora")
    policy = json.loads(asked)["policy"]
    assert policy["mode"] == "hybrid" and policy["monthly_limit_eur"] == 12
    assert policy["routes"]["supervisor"][0]["model"] == "gpt-6-astra"

from tests.test_remote_accounts_v3 import server  # noqa: E402,F401  # the fixture
