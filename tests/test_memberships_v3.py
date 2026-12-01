"""Memberships: the plans first, then Teams, a configurator and worked examples, all priced on the server.

These run with the standard library alone: quote() and the page are pure. The last test runs the page's own arithmetic
in Node, when Node is there, and checks it says what the server says."""
import base64
import copy
import hashlib
import json
import random
import re
import shutil
import subprocess

import pytest

from src.infinito3 import remote_memberships as m
from src.infinito3.remote_memberships import (CATALOG, DEFAULT, EXAMPLES, PRESETS, TEXT, minimum_net_price, money,
                                              page_html, quote)

# The dossier's seven examples: maximum in cents, tax mode, whether something is paid outside INFINITO, and how the
# maximum splits into the fixed fee and the managed consumption.
DOSSIER = {
    "free": (0, "included", True, 0, 0),
    "plus_own": (900, "included", True, 900, 0),
    "plus_active": (2400, "included", False, 900, 1500),
    "pro_autonomous": (13500, "included", False, 3000, 10500),
    "teams_3": (4900, "excluded", True, 4900, 0),
    "teams_8": (25900, "excluded", False, 10900, 15000),
    "teams_20": (160300, "excluded", False, 40300, 120000),
}


def config(name: str) -> dict:
    return copy.deepcopy(dict(EXAMPLES)[name])


@pytest.mark.parametrize("name", list(DOSSIER))
def test_the_seven_examples_of_the_dossier_cost_what_it_says(name):
    maximum, tax, external, fixed, managed = DOSSIER[name]
    q = quote(config(name))
    assert q["valid"] and q["problems"] == []
    assert (q["maximum"], q["tax"], q["external"], q["fixed"]["total"], q["managed"]["total"]) == DOSSIER[name]
    assert q["maximum"] == q["fixed"]["total"] + q["managed"]["total"]


def test_the_examples_are_the_dossiers_in_its_order_and_name_the_teams_tier_they_are():
    assert [name for name, _ in EXAMPLES] == list(DOSSIER)
    variants = [quote(c)["variant"] for _, c in EXAMPLES]
    assert variants == ["free", "plus", "plus", "pro", "teams_basic", "teams_cognitive", "teams_autonomous"]
    company = quote(config("teams_20"))
    assert company["fixed"] == {"license": 4900, "extra_members": 17, "members": 20400, "infrastructure": 15000,
                                "extras": 0, "total": 40300}
    assert company["managed"] == {"brain": 30000, "workers": 90000, "total": 120000}


def test_the_fixed_fee_and_the_managed_consumption_never_mix():
    for _, c in EXAMPLES:
        q = quote(c)
        fixed = q["fixed"]
        assert fixed["total"] == fixed["license"] + fixed["members"] + fixed["infrastructure"] + fixed["extras"]
        assert q["managed"]["total"] == q["managed"]["brain"] + q["managed"]["workers"]
    local = config("plus_active")
    local["brain"]["where"] = "local"
    q = quote(local)
    assert q["managed"] == {"brain": 0, "workers": 0, "total": 0} and q["maximum"] == 900 and q["external"]


def test_a_free_memory_costs_nothing_and_has_nothing_managed_to_charge():
    q = quote(config("free"))
    assert q["maximum"] == 0 and q["managed"]["total"] == 0 and q["notes"] == []
    assert q["estimate"]["brain"] == 0 and q["estimate"]["workers"] == 0
    assert q["external"]  # a brain on the person's PC is not free of cost, only of INFINITO's charge


def test_tax_is_included_for_people_and_never_added_twice_for_companies():
    for name, _ in EXAMPLES:
        q = quote(config(name))
        assert q["tax"] == ("excluded" if q["segment"] == "business" else "included")
        assert q["maximum"] == q["fixed"]["total"] + q["managed"]["total"]  # no tax amount is ever added on top
    page = page_html("es")
    personal = page[page.index('id="plans"'):page.index('id="brain"')]
    teams = page[page.index('id="teams"'):page.index('id="configurator"')]
    assert personal.count("IVA incluido") == 3 and "+ IVA" not in personal
    assert "+ IVA" in teams and "IVA incluido" not in teams
    assert "<b>49 €</b> <small>+ IVA</small>" in page[page.index('id="example-teams_3"'):]


def test_changing_the_plan_the_members_the_extras_or_the_budget_recomputes_the_breakdown():
    company = config("teams_8")
    base = quote(company)
    company["members"] = 9
    assert quote(company)["maximum"] - base["maximum"] == 1200
    company["members"] = 1  # fewer than the three included never takes anything off
    assert quote(company)["fixed"]["members"] == 0 and quote(company)["fixed"]["license"] == 4900
    company["infrastructure"] = True
    assert quote(company)["fixed"]["infrastructure"] == 15000
    personal = config("plus_active")
    personal["budget"]["brain"] = 40
    assert quote(personal)["managed"]["brain"] == 4000 and quote(personal)["maximum"] == 4900
    personal["plan"] = "pro"
    assert quote(personal)["fixed"]["license"] == 3000 and quote(personal)["maximum"] == 7000
    personal["infrastructure"] = True  # an extra for companies only
    assert quote(personal)["fixed"]["infrastructure"] == 0
    personal["members"] = 7  # a personal plan is one person
    assert quote(personal)["fixed"]["members"] == 0


def test_what_a_plan_does_not_include_makes_the_quote_invalid_and_says_why():
    def problems(c):
        return [p["code"] for p in quote(c)["problems"]]

    free = config("free")
    free["brain"]["where"] = "cloud"
    free["budget"]["brain"] = 10
    assert "where" in problems(free)
    free = config("free")
    free["workers"].update(on=True, tasks=5)
    free["budget"]["workers"] = 10
    assert problems(free) == ["workers_plan"]
    free = config("free")
    free["brain"]["frequency"] = "daily"
    free["devices"] = 3
    assert problems(free) == ["devices", "frequency"]
    assert quote(free)["problems"][0] == {"code": "devices", "limit": 2}
    hybrid = config("free")
    hybrid["brain"]["where"] = "hybrid"
    hybrid["brain"]["roles"]["supervisor"] = "cloud"
    hybrid["budget"]["brain"] = 5
    assert quote(hybrid)["problems"] == [{"code": "role_where", "role": "supervisor"}]
    plus = config("plus_active")
    plus["brain"]["profile"] = "advanced"
    assert problems(plus) == ["profile"]
    plus["brain"]["profile"] = "custom"
    plus["brain"]["tiers"]["investigator"] = "advanced"
    assert quote(plus)["problems"] == [{"code": "role_tier", "role": "investigator"}]
    assert not quote(plus)["valid"]


def test_a_profile_dearer_per_cycle_than_the_limit_cannot_be_chosen():
    pro = config("pro_autonomous")
    pro["budget"]["brain"] = 1  # one advanced cycle of three roles is 1,35 €
    assert quote(pro)["problems"] == [{"code": "cycle_over_budget", "cycle_c": 135}]
    pro = config("pro_autonomous")
    pro["budget"]["daily"] = 1
    assert [p["code"] for p in quote(pro)["problems"]] == ["cycle_over_daily"]  # a 0,75 € task still fits
    pro["workers"]["minutes"] = 30
    assert [p["code"] for p in quote(pro)["problems"]] == ["cycle_over_daily", "task_over_daily"]
    pro = config("pro_autonomous")
    pro["workers"].update(tier="advanced", minutes=480)  # 72 € a task, more than the 60 € budget
    assert quote(pro)["problems"] == [{"code": "task_over_budget", "task_c": 7200}]


def test_a_budget_short_of_the_estimate_pauses_and_never_charges_more():
    pro = config("pro_autonomous")
    pro["brain"]["context"] = "large"  # 2,70 € a cycle, 31 cycles: more than the 45 € budget
    pro["workers"]["tasks"] = 200  # 0,75 € a task: 150 € of work against 60 €
    q = quote(pro)
    assert q["valid"] and q["maximum"] == 13500
    assert {"code": "brain_short", "covered": 16, "cycles": 31} in q["notes"]
    assert {"code": "workers_short", "covered": 80, "tasks": 200} in q["notes"]
    assert "no se cobra más" in TEXT["es"]["notes"]["brain_short"]


def test_the_cloud_without_a_budget_and_a_daily_limit_above_the_month_are_refused():
    plus = config("plus_active")
    plus["budget"]["brain"] = 0
    assert quote(plus)["problems"] == [{"code": "brain_budget"}]
    pro = config("pro_autonomous")
    pro["budget"]["workers"] = 0
    assert [p["code"] for p in quote(pro)["problems"]] == ["workers_budget"]
    plus = config("plus_active")
    plus["budget"]["daily"] = 16
    assert quote(plus)["problems"] == [{"code": "daily_over_monthly"}]
    local = config("plus_own")
    local["budget"]["daily"] = 1  # nothing managed to limit
    assert quote(local)["problems"] == [{"code": "daily_over_monthly"}]


def test_frequency_and_the_most_cycles_set_the_estimate():
    plus = config("plus_active")
    assert quote(plus)["estimate"]["cycles"] == 31 and quote(plus)["estimate"]["brain"] == 930
    plus["brain"]["max_cycles"] = 10
    assert quote(plus)["estimate"]["cycles"] == 10
    plus["brain"]["frequency"] = "weekly"
    assert quote(plus)["estimate"]["cycles"] == 5
    plus["brain"].update(frequency="events", max_cycles=200)
    assert quote(plus)["estimate"]["cycles"] == 200
    plus["brain"]["context"] = "small"
    assert quote(plus)["estimate"]["cycle"] == 15


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_gives_a_valid_configuration_on_every_plan_it_can_land_on(name):
    preset = PRESETS[name]
    for plan_id, plan in CATALOG["plans"].items():
        c = copy.deepcopy(DEFAULT)
        c["plan"] = plan_id
        chosen = preset[plan["segment"]]
        c.update(copy.deepcopy({"brain": chosen["brain"], "workers": chosen["workers"], "budget": chosen["budget"]}))
        if plan["segment"] == "personal" and m.PERSONAL.index(plan_id) < m.PERSONAL.index(preset["min_plan"]):
            c["plan"] = preset["min_plan"]
        q = quote(c)
        assert q["valid"], (name, plan_id, q["problems"])
    assert PRESETS["memory"]["personal"]["workers"]["on"] is False  # workers start off


def test_the_catalog_is_versioned_in_whole_cents_and_only_a_demo():
    assert CATALOG["status"] == "demo" and CATALOG["version"] and CATALOG["currency"] == "EUR"
    assert CATALOG["decided"] == ["free", "plus", "pro"]
    assert [CATALOG["plans"][p]["price"] for p in ("free", "plus", "pro", "teams")] == [0, 900, 3000, 4900]
    teams = CATALOG["plans"]["teams"]
    assert (teams["members_included"], teams["member_price"], teams["departments"], teams["devices"]) == (3, 1200, 3, 10)

    def cents(value):
        if isinstance(value, dict):
            return all(cents(v) for v in value.values())
        if isinstance(value, list):
            return all(cents(v) for v in value)
        return not isinstance(value, float)

    assert cents(CATALOG)  # never a float anywhere
    assert all(plan["workers"] == "none" or plan["segment"] for plan in CATALOG["plans"].values())
    page = page_html("es")
    assert 'disabled data-contract' in page and "Contratar · Próximamente" in page
    assert "Solicitar presupuesto · Próximamente" in page and "action=" not in page and 'method="post"' not in page
    assert "form-action 'none'" in m.POLICY


def test_the_minimum_net_price_keeps_the_margin_on_the_direct_cost():
    assert minimum_net_price(10000, 60) == 25000  # the dossier's 100 € at 60 %
    assert minimum_net_price(10000, 0) == 10000
    assert minimum_net_price(100, 33) == 150  # 149,25 rounded up, never down
    for cost, margin in ((100, 100), (100, -1), (-1, 10)):
        with pytest.raises(ValueError):
            minimum_net_price(cost, margin)


def test_money_is_written_as_the_dossier_writes_it():
    assert [money(c, "es") for c in (0, 900, 160300, 1250, 4185)] == ["0 €", "9 €", "1.603 €", "12,50 €", "41,85 €"]
    assert [money(c, "en") for c in (0, 160300, 1250)] == ["€0", "€1,603", "€12.50"]


@pytest.mark.parametrize("lang", ["es", "en"])
def test_the_plans_come_first_then_the_brain_teams_the_configurator_and_the_examples(lang):
    page = page_html(lang)
    t = TEXT[lang]
    order = [page.index(f'id="{section}"') for section in ("plans", "brain", "teams", "configurator", "examples",
                                                          "promises")]
    assert order == sorted(order)
    cards = [page.index(f'id="plan-{plan}"') for plan in ("free", "plus", "pro", "teams")]
    assert cards == sorted(cards) and cards[-1] > page.index('id="teams"')
    for cents in (0, 900, 3000, 4900):
        assert f"<b>{money(cents, lang)}</b>" in page
    assert t["brain_title"] in page and t["teams_title"] in page and t["no_managed"] in page
    for name, (title, _) in t["examples"].items():
        assert f'id="example-{name}"' in page and title in page
    for name, _ in EXAMPLES:
        assert money(DOSSIER[name][0], lang) in page[page.index(f'id="example-{name}"'):]
    assert t["examples_sub"] in page


def test_the_page_says_the_price_depends_on_how_intelligent_the_brain_is_and_that_it_is_configurable():
    page = page_html("es")
    assert "El precio depende de lo inteligente que sea tu cerebro" in page
    assert "Por eso es configurable" in page
    assert "Tu memoria, tu cerebro,<span>tus reglas.</span>" in page
    assert "El cerebro de tu empresa, desde 49 € al mes" in page
    for preset in ("Memoria", "Cerebro activo", "Cerebro autónomo"):
        assert f'>{preset}<small>' in page


@pytest.mark.parametrize("lang", ["es", "en"])
def test_the_page_runs_only_its_own_script_allowed_by_its_hash(lang):
    page = page_html(lang)
    scripts = re.findall(r"<script([^>]*)>(.*?)</script>", page, flags=re.S)
    assert len(scripts) == 2
    (data_attributes, data), (code_attributes, code) = scripts
    assert data_attributes == ' type="application/json" id="m-data"' and code_attributes == ""
    digest = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()
    assert digest == m.SCRIPT_HASH and f"script-src 'sha256-{digest}'" in m.POLICY
    assert "'unsafe-inline'" not in m.POLICY.split("script-src")[1].split(";")[0]
    assert "default-src 'none'" in m.POLICY and "frame-ancestors 'none'" in m.POLICY
    assert "<" not in data  # nothing in the data block can close it
    blob = json.loads(data)
    assert blob["catalog"] == json.loads(json.dumps(CATALOG)) and blob["lang"] == lang
    assert blob["examples"]["teams_20"] == json.loads(json.dumps(dict(EXAMPLES)["teams_20"]))
    assert not re.search(r'<(img|link|iframe)\b', page) and " src=" not in page


def test_no_field_asks_for_a_key_a_password_or_a_card():
    page = page_html("es")
    fields = re.findall(r'<(?:input|select)[^>]*name="([^"]+)"', page)
    assert fields and 'type="password"' not in page
    for name in fields:
        assert not re.search(r"key|token|secret|password|card|iban", name), name
    assert "nunca te pide una clave de API" in page and "nunca aquí" in page


@pytest.mark.parametrize("lang", ["es", "en"])
def test_it_promises_nothing_it_cannot_back(lang):
    page = page_html(lang)
    text = re.sub(r"<[^>]+>", " ", page.split("<script")[0]).lower()
    for claim in ("24/7", "24 horas", "24 hours", " iq", "coeficiente", "garantizamos", "we guarantee", "ilimitad",
                  "unlimited"):
        assert claim not in text, claim
    t = TEXT[lang]
    assert t["soon"] in page and t["launch"] in page and t["examples_sub"] in page
    assert ("no borramos tus recuerdos" if lang == "es" else "does not delete your memories") in page
    assert ("exportarlos" if lang == "es" else "export them") in page
    assert t["teams_apart"] in page and t["subject"] in page


def test_every_field_has_a_label_and_the_breakdown_is_announced_on_any_screen():
    page = page_html("es")
    for field in re.findall(r'<(?:input|select) id="(f-[^"]+)"', page):
        assert f'for="{field}"' in page or re.search(rf'<label[^>]*><input type="checkbox" name="[^"]+"\s+id="{field}"',
                                                     page), field
    for name in ("segment", "plan", "where", "profile"):
        radios = re.findall(rf'<label class="choice"[^>]*><input type="radio" name="{name}"', page)
        assert radios, name
    assert 'aria-live="polite"' in page and 'name="viewport"' in page
    assert "@media (max-width: 54rem)" in m.STYLE and 'class="quote-bar"' in page
    assert ":focus-visible" in m.STYLE


def test_the_configurator_opens_on_plus_with_an_active_brain_already_worked_out():
    page = page_html("es")
    panel = page[page.index('<aside class="quote"'):page.index("</aside>")]
    assert '<b id="q-max">24 €</b>' in panel and '<span id="q-variant">Plus</span>' in panel
    assert "Acepto un máximo de 24 € al mes" in panel
    assert '<button type="button" id="q-save" disabled>' in panel  # a maximum is confirmed before saving
    assert "unos 31 ciclos al mes a 0,30 € cada uno, unos 9,30 €" in panel
    assert 'name="plan" value="plus" checked' in page and 'name="where" value="cloud" checked' in page


def _random_config(rng: random.Random) -> dict:
    bounds = CATALOG["bounds"]

    def number(key):
        low, high = bounds[key]
        return rng.choice([low, high, rng.randint(low, min(high, low + 40)), rng.randint(low, high)])

    return {"plan": rng.choice(list(CATALOG["plans"])), "members": number("members"), "devices": number("devices"),
            "infrastructure": rng.random() < .5,
            "brain": {"where": rng.choice(m.WHERE), "roles": {r: rng.choice(["local", "api", "cloud"]) for r in m.ROLES},
                      "profile": rng.choice(m.PROFILES), "tiers": {r: rng.choice(m.TIERS) for r in m.ROLES},
                      "frequency": rng.choice(m.FREQUENCIES), "context": rng.choice(m.CONTEXTS),
                      "max_cycles": number("max_cycles"), "concurrency": number("concurrency")},
            "workers": {"on": rng.random() < .5, "tier": rng.choice(m.TIERS), "tasks": number("tasks"),
                        "minutes": number("minutes"), "concurrency": number("workers_concurrency")},
            "budget": {"brain": rng.choice([0, 1, 15, number("budget_brain")]),
                       "workers": rng.choice([0, 1, 60, number("budget_workers")]),
                       "daily": rng.choice([0, 0, 1, number("budget_daily")])}}


def test_the_browser_works_out_the_same_quote_as_the_server():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed here")
    rng = random.Random(20261201)
    configs = [c for _, c in EXAMPLES] + [DEFAULT] + [_random_config(rng) for _ in range(500)]
    amounts = [0, 1, 9, 10, 99, 100, 900, 1250, 4185, 160300, 123456789]
    harness = (m.QUOTE_JS + "\nconst input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
               "process.stdout.write(JSON.stringify({quotes: input.configs.map(c => quote(input.catalog, c)),"
               " money: input.amounts.map(a => [money(a, 'es'), money(a, 'en')])}));")
    run = subprocess.run([node, "-e", harness], input=json.dumps({"catalog": CATALOG, "configs": configs,
                                                                  "amounts": amounts}),
                         capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stderr
    answer = json.loads(run.stdout)
    for c, theirs in zip(configs, answer["quotes"]):
        assert theirs == json.loads(json.dumps(quote(c))), c
    assert answer["money"] == [[money(a, "es"), money(a, "en")] for a in amounts]
    assert sum(1 for q in answer["quotes"] if q["valid"]) > 20 and sum(1 for q in answer["quotes"] if q["notes"]) > 20
