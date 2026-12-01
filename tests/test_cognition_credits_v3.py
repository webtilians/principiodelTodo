"""The cognitive engine's page made usable, with INFINITO's credits calculator (src/infinito3/remote_credits.py and
src/infinito3/remote_cognition_profile.py).

What is tested: what one use costs comes from the measured tokens at each model's price, rounded up, with INFINITO's
margin; how long a balance lasts, what spends most and the one change that makes it last longest; a balance of 0 €
and everything in the PC; the browser's copy of the arithmetic gives the same answers as the server; the cards make a
policy the page and the engine accept, where the place and the payment follow from the routes; a cloud model with no
monthly cap is refused, since the engine would not spend; and the page, its script and its policy, the whole way.
"""
import copy
import json
import random
import re
import shutil
import subprocess

import pytest

from cognition import profiles
from src.infinito3 import remote_cognition_profile as page
from src.infinito3 import remote_credits as credits
from src.infinito3.remote_cognition import Refused

T = page.TEXT["es"]


def config(supervisor="astra", investigator="sol", observer="luna", frequency="daily", reviews=1, workers=(),
           balance=20, custom=None):
    return {"models": {"supervisor": supervisor, "investigator": investigator, "observer": observer},
            "custom": custom or {}, "frequency": frequency, "reviews": reviews,
            "workers": [{"model": m, "tasks": n} for m, n in workers], "balance": balance}


def cards(**fields):
    form = {"supervisor_choice": "astra", "investigator_choice": "sol", "observer_choice": "luna",
            "baseline_choice": "observer", "frequency": "daily", "monthly_limit_eur": "20",
            "max_input_chars": "110000", "max_output": "12000", "timeout": "900"}
    form.update(fields)
    return form


# --- what a use costs ---------------------------------------------------------------------------------------------------

def test_a_use_costs_its_measured_tokens_at_the_models_price_rounded_up():
    # 21,431 tokens in at $10 and 8,440 out at $50 a million: 0.214310 + 0.422000 €
    assert credits.per_use("supervisor", 10, 50) == 636_310
    assert credits.per_use("supervisor", 0, 0) == 0
    assert credits.cents(0.075) == 8 and credits.cents(0.1) == 10 and credits.cents(2) == 200
    with_margin = dict(credits.CREDITS, margin_percent=20)
    assert credits.per_use("supervisor", 10, 50, with_margin) == 795_388  # 636,310 / 0.8, rounded up
    for use, tokens in credits.CREDITS["uses"].items():
        assert tokens["in"] > 0 and tokens["out"] > 0
        assert tokens["measured"] > 0 or use == "worker"  # only a worker's task is still an assumption


def test_the_cards_are_routes_the_page_and_the_engine_accept():
    for name, card in credits.CREDITS["models"].items():
        assert card["provider"] in page.CATALOG and card["provider"] in profiles.CATALOG
        assert page.MODEL.fullmatch(card["model"])
        assert (card["price_in"] == card["price_out"] == 0) == page.CATALOG[card["provider"]][1], name
    assert credits.CREDITS["order"] == ["astra", "sol", "luna", "local"]
    assert credits.CREDITS["status"] == "demo" and credits.CREDITS["margin_percent"] == 0


def test_how_long_a_balance_lasts_what_spends_most_and_how_to_make_it_last():
    q = credits.quote(config(workers=[("sol", 3)]))
    assert [(line["key"], line["uses"]) for line in q["lines"]] == [
        ("supervisor", 1), ("investigator", 1), ("observer", 1), ("worker0", 3)]
    assert q["daily"] == sum(line["each"] * line["uses"] for line in q["lines"]) == 636_310 + 73_064 + 4_650 + 3 * 140_000
    assert q["monthly"] == 30 * q["daily"] and q["limit"] == 35 and q["days"] == 20_000_000 // q["daily"] == 17
    assert q["top"] == {"choice": "supervisor", "model": "astra", "daily": 636_310, "share": 56}
    assert q["tip"]["choice"] == "supervisor" and q["tip"]["model"] == "sol" and q["tip"]["days"] == 32
    assert [p["euros"] for p in q["packs"]] == [10, 20, 50]
    assert q["packs"][1]["uses"][0] == 20_000_000 // 636_310 == 31 and q["packs"][1]["days"] == 17
    said = page.sentences(T, q, [0], "es")
    assert said == {"lasts": "Con 20 € te llega para 17 días.", "per_day": "1,13 € al día · 34,02 € al mes",
                    "top": "Lo que más gasta: el supervisor con Astra (56 %).",
                    "tip": "Para que dure más: si el supervisor usa Sol, te llega para 32 días."}


def test_at_night_the_supervisor_also_studies_and_every_hour_counts_the_reviews():
    night = credits.quote(config(frequency="night"))
    study = [line for line in night["lines"] if line["key"] == "study"]
    assert len(study) == 1 and study[0]["model"] == "astra" and study[0]["each"] == credits.per_use("study", 10, 50)
    assert night["top"]["choice"] == "supervisor" and night["top"]["daily"] == 636_310 + study[0]["each"]
    hourly = credits.quote(config(frequency="continuous", reviews=6))
    assert all(line["uses"] == 6 for line in hourly["lines"]) and hourly["daily"] == 6 * credits.quote(config())["daily"]
    assert credits.quote(config(reviews=6))["daily"] == credits.quote(config())["daily"]  # once a day is once a day


def test_a_balance_of_nothing_and_everything_in_the_pc():
    empty = credits.quote(config(balance=0))
    assert empty["days"] == 0 and all(p["days"] is not None for p in empty["packs"])
    assert page.sentences(T, empty, [], "es")["lasts"] == "Con 0 € no te llega ni para un día."
    free = credits.quote(config("local", "local", "local", workers=[("local", 5)]))
    assert free["daily"] == free["monthly"] == free["limit"] == 0
    assert free["days"] is None and free["top"] is None and free["tip"] is None
    assert all(p["days"] is None and set(p["uses"]) == {None} for p in free["packs"])
    said = page.sentences(T, free, [0], "es")
    assert said == {"lasts": T["profile_all_free"], "per_day": "", "top": "", "tip": ""}
    rows, foot = page.table(T, free, [0], "es")
    assert rows.count("Gratis") == 8 and foot.count(T["profile_unlimited"]) == 3
    # one paid role left: putting it in the PC makes everything free
    almost = credits.quote(config("luna", "local", "local"))
    assert almost["tip"]["model"] == "local" and almost["tip"]["days"] is None
    assert page.sentences(T, almost, [], "es")["tip"] == "Si el supervisor trabaja en tu PC, todo queda gratis."


def test_another_model_is_counted_at_its_own_price():
    q = credits.quote(config(supervisor="custom", custom={"supervisor": [0.3, 1.2]}))
    assert q["lines"][0]["each"] == credits.per_use("supervisor", 0.3, 1.2)
    assert q["tip"]["choice"] == "investigator"  # a model of its own has no cheaper card to move to


@pytest.mark.parametrize("micro,es,en", [(0, "0 €", "€0"), (1, "0,001 €", "€0.001"), (3_654, "0,004 €", "€0.004"),
                                         (9_000, "0,009 €", "€0.009"), (9_001, "0,01 €", "€0.01"),
                                         (14_999, "0,01 €", "€0.01"), (15_000, "0,02 €", "€0.02"),
                                         (636_310, "0,64 €", "€0.64"), (20_000_000, "20 €", "€20"),
                                         (1_603_100_000, "1.603,10 €", "€1,603.10")])
def test_euros_are_written_as_people_read_them(micro, es, en):
    assert credits.eur(micro, "es") == es and credits.eur(micro, "en") == en


def _random_config(rng):
    models = list(credits.CREDITS["models"]) + ["custom"]
    picked = {role: rng.choice(models) for role in credits.ENGINE}
    custom = {role: [rng.choice([0, 0.07, 0.3, 2, 15, 75]), rng.choice([0, 0.5, 1.2, 10, 75])]
              for role in credits.ENGINE if picked[role] == "custom"}
    workers = [{"model": rng.choice(list(credits.CREDITS["models"])), "tasks": rng.randint(0, 50)}
               for _ in range(rng.randint(0, 4))]
    return {"models": picked, "custom": custom, "frequency": rng.choice(credits.FREQUENCIES),
            "reviews": rng.randint(1, 24), "workers": workers, "balance": rng.choice([0, 1, 10, 20, 50, 9999])}


def test_the_browser_works_out_the_same_as_the_server():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed here")
    rng = random.Random(20261201)
    configs = [config(), config(frequency="night"), config("local", "local", "local", balance=0)] + [
        _random_config(rng) for _ in range(500)]
    amounts = [0, 1, 999, 1000, 1001, 3654, 9000, 9001, 9999, 10000, 14999, 15000, 636310, 20000000, 1603100000]
    harness = (credits.CREDITS_JS + "\nconst input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
               "process.stdout.write(JSON.stringify({quotes: input.configs.map(c => quote(input.catalog, c)),"
               " eur: input.amounts.map(a => [eur(a, 'es'), eur(a, 'en')])}));")
    run = subprocess.run([node, "-e", harness], input=json.dumps({"catalog": credits.CREDITS, "configs": configs,
                                                                  "amounts": amounts}),
                         capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stderr
    answer = json.loads(run.stdout)
    for c, theirs in zip(configs, answer["quotes"]):
        assert theirs == json.loads(json.dumps(credits.quote(c))), c
    assert answer["eur"] == [[credits.eur(a, "es"), credits.eur(a, "en")] for a in amounts]
    assert sum(1 for q in answer["quotes"] if q["tip"]) > 100 and sum(1 for q in answer["quotes"] if not q["daily"]) > 0


# --- the cards make the policy ----------------------------------------------------------------------------------------------

def test_the_cards_make_a_policy_the_page_and_the_engine_accept():
    kept = page.validate(page.from_form(cards(frequency="night", night_from="3", night_until="7")))
    assert kept["mode"] == "cloud" and kept["payment"] == "byok" and kept["monthly_limit_eur"] == 20
    assert kept["night_hours"] == [3, 7]
    assert kept["routes"]["supervisor"][0] == {"provider": "openai", "model": "gpt-6-astra", "price_in": 10,
                                               "price_out": 50, "max_input_chars": 110000, "max_output": 12000,
                                               "timeout": 900}
    assert kept["routes"]["baseline"] == kept["routes"]["observer"]  # the control follows the observer
    profile = profiles.from_policy(kept)
    assert profile["routes"]["supervisor"][0]["base_url"] == "https://api.openai.com/v1"


def test_where_it_works_and_how_it_is_paid_follow_from_the_cards():
    local = page.validate(page.from_form(cards(supervisor_choice="local", investigator_choice="local",
                                               observer_choice="local", monthly_limit_eur="15")))
    assert local["mode"] == "local" and local["payment"] == "free" and local["monthly_limit_eur"] == 0
    mixed = page.validate(page.from_form(cards(observer_choice="local")))
    assert mixed["mode"] == "hybrid" and mixed["payment"] == "byok"
    assert mixed["routes"]["baseline"][0]["provider"] == "ollama"
    with pytest.raises(Refused, match="cloud_limit"):  # with 0 the engine's ledger lets nothing through
        page.validate(page.from_form(cards(monthly_limit_eur="0")))
    assert page.error_text(T, Refused("cloud_limit")) == T["profile_errors"]["cloud_limit"]


def test_another_model_and_a_control_of_its_own_come_from_the_advanced_fields():
    form = cards(supervisor_choice="custom", supervisor_provider="anthropic", supervisor_model="claude-opus-5-5",
                 supervisor_price_in="15", supervisor_price_out="75", baseline_choice="",
                 baseline_provider="deepseek", baseline_model="deepseek-chat", baseline_price_in="0,3",
                 baseline_price_out="1.2")
    kept = page.validate(page.from_form(form))
    assert kept["routes"]["supervisor"][0]["model"] == "claude-opus-5-5"
    assert kept["routes"]["baseline"][0]["provider"] == "deepseek" and kept["routes"]["baseline"][0]["price_in"] == 0.3
    with pytest.raises(Refused, match="provider"):  # «Otro modelo» with nothing filled in
        page.validate(page.from_form(cards(supervisor_choice="custom")))


def test_the_page_shows_the_saved_choice_on_its_cards():
    data = {}
    page.request(data, page.validate(page.from_form(cards())), 0)
    shown = page.body(T, data, "c", lambda **f: "")
    for role, card in (("supervisor", "astra"), ("investigator", "sol"), ("observer", "luna")):
        assert f'name="{role}_choice" value="{card}" checked' in shown
    assert 'name="baseline_choice" value="observer" checked' in shown
    assert "Con 20 € te llega para" in shown and "<script" not in shown  # no nonce, no script
    assert "propia clave" not in shown and not re.search(r"OPENAI_API_KEY|api\.openai\.com", shown)
    assert T["profile_states"]["unknown"] in shown and T["profile_demo"] in shown


def test_the_script_comes_with_its_nonce_and_its_data_cannot_close_it():
    words = copy.deepcopy(T)
    words["profile_free"] = "</script><b>x"
    shown = page.body(words, {}, "c", lambda **f: "", nonce="n0nce")
    assert shown.count('<script nonce="n0nce">') == 1 and shown.count("</script>") == 2
    assert page.csp("default-src 'none'", "n0nce") == "default-src 'none'; script-src 'nonce-n0nce'"


def test_what_is_asked_is_said_with_the_cards_names():
    form = cards(baseline_choice="", baseline_provider="deepseek", baseline_model="deepseek-chat",
                 baseline_price_in="0.3", baseline_price_out="1.2")
    data = {}
    page.request(data, page.validate(page.from_form(form)), 0)
    shown = page.body(T, data, "c", lambda **f: "")
    assert ("Supervisor: Astra · Investigador: Sol · Observador: Luna · Línea base: DeepSeek · deepseek-chat"
            in shown)
    assert 'name="baseline_choice" value="observer">' in shown  # unticked: the control has a model of its own
