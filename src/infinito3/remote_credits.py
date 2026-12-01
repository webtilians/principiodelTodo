"""INFINITO credits: what each model costs per use and how long a balance lasts, for the cognitive engine's page.

Enrique's decision of 01/12/2026 (docs/INFINITO_COGNITION_ACTIVATION_ADR_2026-12-01.md, section 11): people never buy
tokens or set keys; INFINITO sells the inference from its own keys as credits, and the page shows plainly what a
balance gives: «with 20 € and these models, so many uses». Choosing Astra for the supervisor and so many uses a day
has to say at once how many days the credits last.

Nothing is sold here. CREDITS is a demo (ADR invariant 6): there is no balance, no ledger and no charge, the person
types the balance they want to try, and the price of a use is the provider's cost with no margin, which Enrique has
still to set (ADR section 7). quote() is the authority; CREDITS_JS is the same arithmetic for the page, only so the
figures move as the person chooses, and a test runs both on the same inputs and keeps them equal.

A «use» is a unit the person recognises, never a token. What one use spends was measured in the engine's own diary up
to 01/12/2026, on its real calls to cloud models: the mean input and output tokens of each role (output counts the
reasoning tokens, so it is on the high side). The cost of a use with a model is those tokens at the model's price, the
provider's dollars counted as euros, which is also on the high side. A worker's task is not measured yet: its tokens
are an assumption, said so on the page, until the workers' pilot measures them.

Money is kept in whole micro-euros (µ€, a millionth of a euro), so the server and the browser count the same.
"""
import math

ENGINE = ("supervisor", "investigator", "observer")  # the roles the person chooses a model for, in the page's order
FREQUENCIES = ("daily", "night", "continuous")

CREDITS = {
    "version": "2026-12-01-demo1",
    "status": "demo",
    "currency": "EUR",
    # INFINITO's margin on the provider's cost, in percent. 0 until Enrique sets it: the demo shows the cost.
    "margin_percent": 0,
    "days_per_month": 30,
    "packs": [10, 20, 50],
    # Dearest first: a tip moves one choice one step down this list.
    "order": ["astra", "sol", "luna", "local"],
    # Each model the page offers, with the route it saves for the engine (remote_cognition_profile.py validates it as
    # any other) and its price in dollars per million tokens, from the engine's own price list.
    "models": {
        "local": {"provider": "ollama", "model": "qwen3.8-motor", "price_in": 0, "price_out": 0},
        "luna": {"provider": "openai", "model": "gpt-6-luna", "price_in": 0.1, "price_out": 0.5},
        "sol": {"provider": "openai", "model": "gpt-6-sol", "price_in": 2, "price_out": 10},
        "astra": {"provider": "openai", "model": "gpt-6-astra", "price_in": 10, "price_out": 50},
    },
    # Mean tokens of one use, and how many real ones were measured (0: an assumption).
    "uses": {
        "supervisor": {"in": 21431, "out": 8440, "measured": 8},      # one review of the day
        "investigator": {"in": 7422, "out": 5822, "measured": 9},     # one set of hypotheses
        "observer": {"in": 14334, "out": 6433, "measured": 23},       # one pass on what is new, with its control
        "study": {"in": 76408, "out": 65730, "measured": 6},          # one night of study: 12 or 13 passes and a close
        "worker": {"in": 30000, "out": 8000, "measured": 0},          # one task: not measured yet
    },
    "bounds": {"reviews": [1, 24], "tasks": [0, 50], "workers": [0, 4], "balance": [0, 10000]},
}


def cents(price) -> int:
    """Dollars per million tokens as whole cents per million, rounded up: 0.075 is 8."""
    return math.ceil(round(float(price) * 100, 6))


def per_use(use: str, price_in, price_out, catalog: dict = CREDITS) -> int:
    """What one use costs, in µ€, rounded up: the tokens at the price, then INFINITO's margin."""
    tokens = catalog["uses"][use]
    cost = -(-(tokens["in"] * cents(price_in) + tokens["out"] * cents(price_out)) // 100)
    return -(-cost * 100 // (100 - catalog["margin_percent"]))


def _price(config: dict, choice: str, model: str, catalog: dict):
    if model == "custom":
        return config["custom"][choice]
    found = catalog["models"][model]
    return found["price_in"], found["price_out"]


def _daily(config: dict, catalog: dict) -> tuple:
    """The lines of a day, each with its uses and what one costs, and their sum."""
    models, frequency = config["models"], config["frequency"]
    reviews = config["reviews"] if frequency == "continuous" else 1
    lines = []
    for role in ENGINE:
        lines.append({"key": role, "choice": role, "model": models[role], "uses": reviews,
                      "each": per_use(role, *_price(config, role, models[role], catalog), catalog)})
        if role == "supervisor" and frequency == "night":
            lines.append({"key": "study", "choice": role, "model": models[role], "uses": 1,
                          "each": per_use("study", *_price(config, role, models[role], catalog), catalog)})
    for index, worker in enumerate(config["workers"]):
        choice = f"worker{index}"
        lines.append({"key": choice, "choice": choice, "model": worker["model"], "uses": worker["tasks"],
                      "each": per_use("worker", *_price(config, choice, worker["model"], catalog), catalog)})
    for line in lines:
        line["daily"] = line["each"] * line["uses"]
    return lines, sum(line["daily"] for line in lines)


def _moved(config: dict, choice: str, model: str) -> dict:
    changed = {**config, "models": dict(config["models"]), "workers": [dict(w) for w in config["workers"]]}
    if choice.startswith("worker"):
        changed["workers"][int(choice[6:])]["model"] = model
    else:
        changed["models"][choice] = model
    return changed


def quote(config: dict, catalog: dict = CREDITS) -> dict:
    """What a choice costs a day and a month, in µ€, how many days a balance lasts, what spends most, the one change
    that would make it last longest, and what each pack gives. config is well formed, as the page builds it:
    {"models": {role: model id or "custom"}, "custom": {choice: [price_in, price_out]}, "frequency": ...,
    "reviews": n, "workers": [{"model": id, "tasks": n}], "balance": whole euros}. CREDITS_JS is this same function."""
    lines, daily = _daily(config, catalog)
    balance = config["balance"] * 1_000_000
    days = balance // daily if daily else None
    spent = {}
    for line in lines:
        spent[line["choice"]] = spent.get(line["choice"], 0) + line["daily"]
    top = None
    for line in lines:
        if line["key"] != "study" and spent[line["choice"]] > 0 and (top is None or spent[line["choice"]] > top["daily"]):
            top = {"choice": line["choice"], "model": line["model"], "daily": spent[line["choice"]],
                   "share": spent[line["choice"]] * 100 // daily}
    tip = None
    order = catalog["order"]
    for line in lines:
        if line["key"] == "study" or line["model"] not in order or line["model"] == order[-1]:
            continue
        cheaper = order[order.index(line["model"]) + 1]
        _, after = _daily(_moved(config, line["choice"], cheaper), catalog)
        if after < daily and (tip is None or after < tip["daily"]):
            tip = {"choice": line["choice"], "model": cheaper, "daily": after,
                   "days": balance // after if after else None}
    packs = []
    for euros in catalog["packs"]:
        amount = euros * 1_000_000
        packs.append({"euros": euros, "days": amount // daily if daily else None,
                      "uses": [amount // line["each"] if line["each"] else None for line in lines]})
    monthly = daily * catalog["days_per_month"]
    return {"catalog": catalog["version"], "lines": lines, "daily": daily, "monthly": monthly,
            "balance": balance, "days": days, "top": top, "tip": tip, "packs": packs,
            "limit": -(-monthly // 1_000_000)}


def eur(micro: int, lang: str) -> str:
    """µ€ as the page writes them: 0 €, 0,004 € (under a cent, to the thousandth, rounded up), 0,64 €, 20 € and
    1.603,10 € (to the cent, half up); €0.004 and €1,603.10 in English."""
    sep, group = ("," if lang == "es" else "."), ("." if lang == "es" else ",")
    if micro == 0:
        text = "0"
    elif micro < 10_000:
        text = f"0{sep}{-(-micro // 1000):03d}" if micro < 9_001 else f"0{sep}01"
    else:
        whole, rest = divmod((micro + 5_000) // 10_000, 100)
        text = f"{whole:,}".replace(",", group) + (f"{sep}{rest:02d}" if rest else "")
    return f"{text} €" if lang == "es" else f"€{text}"


def count(number: int, lang: str) -> str:
    return f"{number:,}".replace(",", "." if lang == "es" else ",")


# The arithmetic of quote() and eur(), for the page. Pure functions: a test runs them in Node against the server's.
CREDITS_JS = r"""
function cents(p) { return Math.ceil(Math.round(p * 100 * 1e6) / 1e6); }
function perUse(C, use, pin, pout) {
  var t = C.uses[use], cost = Math.ceil((t["in"] * cents(pin) + t.out * cents(pout)) / 100);
  return Math.ceil(cost * 100 / (100 - C.margin_percent));
}
function priceOf(C, cfg, choice, model) {
  if (model === "custom") return cfg.custom[choice];
  var m = C.models[model]; return [m.price_in, m.price_out];
}
var ENGINE = ["supervisor", "investigator", "observer"];
function daily(C, cfg) {
  var reviews = cfg.frequency === "continuous" ? cfg.reviews : 1, lines = [];
  ENGINE.forEach(function (role) {
    var model = cfg.models[role], p = priceOf(C, cfg, role, model);
    lines.push({key: role, choice: role, model: model, uses: reviews, each: perUse(C, role, p[0], p[1])});
    if (role === "supervisor" && cfg.frequency === "night")
      lines.push({key: "study", choice: role, model: model, uses: 1, each: perUse(C, "study", p[0], p[1])});
  });
  cfg.workers.forEach(function (w, i) {
    var choice = "worker" + i, p = priceOf(C, cfg, choice, w.model);
    lines.push({key: choice, choice: choice, model: w.model, uses: w.tasks, each: perUse(C, "worker", p[0], p[1])});
  });
  var sum = 0;
  lines.forEach(function (l) { l.daily = l.each * l.uses; sum += l.daily; });
  return [lines, sum];
}
function moved(cfg, choice, model) {
  var models = {}, workers = cfg.workers.map(function (w) { return {model: w.model, tasks: w.tasks}; });
  Object.keys(cfg.models).forEach(function (k) { models[k] = cfg.models[k]; });
  if (choice.indexOf("worker") === 0) workers[parseInt(choice.slice(6), 10)].model = model;
  else models[choice] = model;
  return {models: models, custom: cfg.custom, frequency: cfg.frequency, reviews: cfg.reviews, workers: workers,
          balance: cfg.balance};
}
function quote(C, cfg) {
  var d = daily(C, cfg), lines = d[0], sum = d[1], balance = cfg.balance * 1000000;
  var days = sum ? Math.floor(balance / sum) : null, spent = {}, top = null, tip = null, order = C.order;
  lines.forEach(function (l) { spent[l.choice] = (spent[l.choice] || 0) + l.daily; });
  lines.forEach(function (l) {
    if (l.key !== "study" && spent[l.choice] > 0 && (top === null || spent[l.choice] > top.daily))
      top = {choice: l.choice, model: l.model, daily: spent[l.choice], share: Math.floor(spent[l.choice] * 100 / sum)};
  });
  lines.forEach(function (l) {
    if (l.key === "study" || order.indexOf(l.model) < 0 || l.model === order[order.length - 1]) return;
    var cheaper = order[order.indexOf(l.model) + 1], after = daily(C, moved(cfg, l.choice, cheaper))[1];
    if (after < sum && (tip === null || after < tip.daily))
      tip = {choice: l.choice, model: cheaper, daily: after, days: after ? Math.floor(balance / after) : null};
  });
  var packs = C.packs.map(function (euros) {
    var amount = euros * 1000000;
    return {euros: euros, days: sum ? Math.floor(amount / sum) : null,
            uses: lines.map(function (l) { return l.each ? Math.floor(amount / l.each) : null; })};
  });
  var monthly = sum * C.days_per_month;
  return {catalog: C.version, lines: lines, daily: sum, monthly: monthly, balance: balance, days: days, top: top,
          tip: tip, packs: packs, limit: Math.ceil(monthly / 1000000)};
}
function count(n, lang) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, lang === "es" ? "." : ","); }
function eur(micro, lang) {
  var sep = lang === "es" ? "," : ".", text;
  if (micro === 0) text = "0";
  else if (micro < 10000) {
    if (micro < 9001) { var m = String(Math.ceil(micro / 1000)); text = "0" + sep + "00".slice(m.length - 1) + m; }
    else text = "0" + sep + "01";
  } else {
    var c = Math.floor((micro + 5000) / 10000), whole = Math.floor(c / 100), rest = c % 100;
    text = count(whole, lang) + (rest ? sep + (rest < 10 ? "0" : "") + rest : "");
  }
  return lang === "es" ? text + " €" : "€" + text;
}
"""
