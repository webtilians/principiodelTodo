"""How the person's cognitive engine works, chosen on their memory page: in their PC, in the cloud with their own key,
or both. It is a request, versioned per account: the engine's PC brings it in, the person confirms it there, and only
then does the engine use it (cognition/profiles.py). Consent to spend is never given here: it stays on the PC
(«python -m cognition authorize», or INFINITO Desktop's «Motor cognitivo»), bound to the exact profile.

What this page writes is a policy, not the engine's configuration: each route names a provider from a closed catalogue
(CATALOG), a model, its prices and its limits. It never carries an address, an environment variable's name or a key:
the engine turns each provider into its vetted endpoint and key name with its own copy of the catalogue, so nothing
typed here can point the engine at another server. In this phase each role has one route and there is no fallback,
so no paid alternative can switch on without the person seeing it.

The engine tells back what it applied, whether it may spend, whether it is paused and what it estimates it spent
(cognition_profile_report), and the page shows that next to what was asked. Each save carries the version it was
made from, and a save over a newer version is refused, so two tabs never overwrite each other unseen.

The policy lives with the engine's reviews (remote_cognition.py), sealed with the memory's key.
"""
import html
import json
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

from .remote_cognition import Refused, _clean

ROLES = ("observer", "investigator", "supervisor", "baseline")
# id: (what the page calls it, whether it runs in the person's PC). cognition/profiles.py has the same ids, with
# their endpoints and key names; a test keeps the two lists equal.
CATALOG = {
    "ollama": ("Ollama, en tu PC", True),
    "anthropic": ("Anthropic (Claude)", False),
    "openai": ("OpenAI", False),
    "deepseek": ("DeepSeek", False),
    "gemini": ("Google Gemini", False),
    "openrouter": ("OpenRouter", False),
}
MODES = ("local", "cloud", "hybrid")
PAYMENTS = ("free", "byok")
FREQUENCIES = ("daily", "night", "continuous")
EFFORTS = ("", "none", "low", "medium", "high", "xhigh", "max")
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,199}")
LIMITS = {"max_input_chars": (1, 2_000_000), "max_output": (1, 200_000), "timeout": (1, 3600)}
DEFAULT_ROUTE = {"provider": "ollama", "model": "qwen3.8-motor", "price_in": 0, "price_out": 0,
                 "max_input_chars": 110000, "max_output": 12000, "timeout": 900}
DEFAULT_POLICY = {"mode": "local", "payment": "free", "monthly_limit_eur": 0, "frequency": "night",
                  "night_hours": [4, 8], "fallback": False, "routes": {role: [dict(DEFAULT_ROUTE)] for role in ROLES}}
STATUSES = ("applied", "declined")
# The PC tells the page how it stands on every hourly tick, paused or not: a longer silence means it is not running.
INACTIVE_HOURS = 3

TOOL_DESCRIPTIONS = {
    "cognition_profile": "Only for INFINITO's cognitive engine: the profile the user asked for on their memory page "
                         "(version, policy, when), as JSON. A request: the engine applies it only when the user "
                         "confirms it on the engine's PC, and consent to spend is given there, never here.",
    "cognition_profile_report": "Only for INFINITO's cognitive engine: tell the user's page what the engine applied, "
                                "whether it may spend, whether it is paused and its estimated spending. state is the "
                                "engine's JSON report. Answers with the version the page asks for.",
}
TOOL_HINTS = {
    "cognition_profile": {"title": "The profile the user asked for", "readOnlyHint": True, "openWorldHint": False},
    "cognition_profile_report": {"title": "Tell the page what the engine applied", "readOnlyHint": False,
                                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
}

TEXT = {
    "es": {
        "profile_title": "Cómo trabaja tu motor cognitivo",
        "profile_link": "Elegir cómo trabaja: en tu PC, en la nube o las dos",
        "profile_note": "Aquí eliges los modelos con los que trabaja tu motor cognitivo: en tu PC (gratis), en la nube "
                        "con tu propia clave, o mezclando. Lo que guardes es una petición: tu PC no la usa hasta que la "
                        "confirmas allí, y el permiso para gastar se da siempre en el PC. Las claves nunca pasan por "
                        "aquí: cada proveedor usa su variable de entorno en tu PC.",
        "profile_pc": "En tu PC", "profile_asked": "Lo que pides",
        "profile_no_report": "Tu PC aún no ha contado qué usa. Lo hará en su próxima pasada, o al abrir «Motor "
                             "cognitivo» en INFINITO Desktop.",
        "profile_applied": "Usa la versión {version} de esta página, desde el {at}.",
        "profile_applied_local": "Usa una configuración propia del PC, no una versión de esta página.",
        "profile_legacy_used": "Funciona con la configuración de siempre, sin perfil.",
        "profile_declined": "Tu PC rechazó la versión {version}: {reason}",
        "profile_waiting": "Tu PC aún no ha confirmado la versión {version}. En el PC, abre «Motor cognitivo» en "
                           "INFINITO Desktop y pulsa «Usar esta versión».",
        "profile_authorized": {True: "Puede gastar: sí (lo autorizaste en el PC).",
                               False: "Puede gastar: no. Se le da permiso en el PC, en «Motor cognitivo» de INFINITO "
                                      "Desktop."},
        "profile_paused": {True: "En pausa.", False: "No está en pausa."},
        "profile_spent": "Gasto estimado: hoy {today} € de {cap} €; este mes {month} €{limit}.",
        "profile_spent_limit": " de {limit} €",
        "profile_reported": "Lo contó el {at} ({by}).",
        "profile_inactive": "Tu PC no da señales desde el {at}: puede estar apagado o sin conexión, y mientras "
                            "tanto tu motor no trabaja. Al volver, retoma lo pendiente sin repetir lo ya hecho.",
        "profile_none_asked": "Aún no has pedido ningún perfil: el motor sigue con su configuración de siempre.",
        "profile_version": "Versión {version}, guardada el {at}.",
        "profile_legacy_asked": "Pides volver a la configuración de siempre, sin perfil.",
        "profile_mode": "Dónde trabaja", "profile_payment": "Cómo se paga",
        "profile_modes": {"local": "En tu PC (local)", "cloud": "En la nube", "hybrid": "Mixto (PC y nube)"},
        "profile_payments": {"free": "Gratis: solo modelos locales o rutas de precio cero",
                             "byok": "Con tu propia clave (pagas tú al proveedor)"},
        "profile_monthly": "Tope de gasto al mes (€)",
        "profile_frequency": "Cuándo trabaja",
        "profile_frequencies": {"daily": "Una revisión al día", "night": "Revisión y estudio por la noche",
                                "continuous": "Cada hora, cuando haya recuerdos nuevos"},
        "profile_night": "Horas de la noche: de las", "profile_night_to": "a las",
        "profile_route": "Modelo para los cuatro roles", "profile_provider": "Proveedor", "profile_model": "Modelo",
        "profile_price_in": "Precio de entrada ($ por millón de tokens)",
        "profile_price_out": "Precio de salida ($ por millón de tokens)",
        "profile_more": "Límites del modelo", "profile_context": "Contexto (caracteres)",
        "profile_output": "Salida máxima (tokens)", "profile_timeout": "Espera máxima (segundos)",
        "profile_effort": "Esfuerzo de razonamiento", "profile_effort_default": "el del modelo",
        "profile_per_role": "Usar otro modelo para algún rol",
        "profile_same": "(el de los cuatro roles)",
        "profile_roles": {"observer": "Observador", "investigator": "Investigador", "supervisor": "Supervisor",
                          "baseline": "Línea base"},
        "profile_no_fallback": "En esta versión no hay modelos de reserva: si un proveedor falla, esa llamada no se "
                               "hace, y nunca se pasa en silencio a otro de pago.",
        "profile_save": "Guardar la petición", "profile_legacy": "Volver a la configuración de siempre",
        "profile_saved": "Guardado como versión {version}. Tu PC la verá en su próxima pasada; confírmala allí.",
        "profile_stale": "Mientras editabas, llegó otra versión. Revisa lo que hay ahora y guarda de nuevo.",
        "profile_errors": {
            "mode": "Elige dónde trabaja.", "payment": "Elige cómo se paga.",
            "monthly": "El tope al mes es un número entre 0 y 100.000.",
            "free_limit": "Gratis o en tu PC, el tope de gasto al mes es 0.",
            "local_free": "En tu PC, el motor es gratis: elige «Gratis».",
            "frequency": "Elige cuándo trabaja.", "night": "Las horas de la noche van de 0 a 24, y la primera antes.",
            "provider": "Elige un proveedor de la lista.", "model": "El nombre del modelo solo lleva letras, números "
            "y . _ : / @ -, sin espacios.",
            "price": "Los precios son números entre 0 y 10.000.",
            "local_price": "Un modelo en tu PC no tiene precio: déjalo en 0.",
            "free_price": "Gratis, los modelos en la nube tienen que tener precio 0.",
            "limit": "Los límites del modelo son números enteros positivos.",
            "effort": "Elige un esfuerzo de razonamiento de la lista.",
            "local_mode": "En tu PC, todos los roles usan Ollama.",
            "cloud_mode": "En la nube, ningún rol usa Ollama.",
            "hybrid_mode": "Mixto necesita al menos un rol en tu PC y otro en la nube.",
            "shape": "La petición no tiene la forma esperada.",
        },
    },
    "en": {
        "profile_title": "How your cognitive engine works",
        "profile_link": "Choose how it works: in your PC, in the cloud or both",
        "profile_note": "Here you choose the models your cognitive engine works with: in your PC (free), in the cloud "
                        "with your own key, or a mix. What you save is a request: your PC does not use it until you "
                        "confirm it there, and permission to spend is always given on the PC. Keys never go through "
                        "here: each provider uses its environment variable on your PC.",
        "profile_pc": "On your PC", "profile_asked": "What you ask for",
        "profile_no_report": "Your PC has not said what it uses yet. It will on its next pass, or when you open "
                             "«Motor cognitivo» in INFINITO Desktop.",
        "profile_applied": "It uses version {version} of this page, since {at}.",
        "profile_applied_local": "It uses a configuration of the PC's own, not a version of this page.",
        "profile_legacy_used": "It runs on the usual configuration, without a profile.",
        "profile_declined": "Your PC declined version {version}: {reason}",
        "profile_waiting": "Your PC has not confirmed version {version} yet. On the PC, open «Motor cognitivo» in "
                           "INFINITO Desktop and press «Usar esta versión».",
        "profile_authorized": {True: "May spend: yes (you authorized it on the PC).",
                               False: "May spend: no. Permission is given on the PC, in «Motor cognitivo» of "
                                      "INFINITO Desktop."},
        "profile_paused": {True: "Paused.", False: "Not paused."},
        "profile_spent": "Estimated spending: today €{today} of €{cap}; this month €{month}{limit}.",
        "profile_spent_limit": " of €{limit}",
        "profile_reported": "Told on {at} ({by}).",
        "profile_inactive": "Your PC has not been heard from since {at}: it may be off or offline, and meanwhile your "
                            "engine does not work. When it is back, it takes up what is pending without redoing "
                            "what was done.",
        "profile_none_asked": "You have not asked for a profile yet: the engine keeps its usual configuration.",
        "profile_version": "Version {version}, saved on {at}.",
        "profile_legacy_asked": "You ask to go back to the usual configuration, without a profile.",
        "profile_mode": "Where it works", "profile_payment": "How it is paid",
        "profile_modes": {"local": "In your PC (local)", "cloud": "In the cloud", "hybrid": "Mixed (PC and cloud)"},
        "profile_payments": {"free": "Free: only local models or zero-price routes",
                             "byok": "With your own key (you pay the provider)"},
        "profile_monthly": "Monthly spending cap (€)",
        "profile_frequency": "When it works",
        "profile_frequencies": {"daily": "One review a day", "night": "Review and study at night",
                                "continuous": "Every hour, when there are new memories"},
        "profile_night": "Night hours: from", "profile_night_to": "to",
        "profile_route": "Model for the four roles", "profile_provider": "Provider", "profile_model": "Model",
        "profile_price_in": "Input price ($ per million tokens)",
        "profile_price_out": "Output price ($ per million tokens)",
        "profile_more": "Model limits", "profile_context": "Context (characters)",
        "profile_output": "Maximum output (tokens)", "profile_timeout": "Maximum wait (seconds)",
        "profile_effort": "Reasoning effort", "profile_effort_default": "the model's",
        "profile_per_role": "Use another model for some role",
        "profile_same": "(the four roles' one)",
        "profile_roles": {"observer": "Observer", "investigator": "Investigator", "supervisor": "Supervisor",
                          "baseline": "Baseline"},
        "profile_no_fallback": "In this version there are no fallback models: if a provider fails, that call is not "
                               "made, and it never moves silently to another paid one.",
        "profile_save": "Save the request", "profile_legacy": "Go back to the usual configuration",
        "profile_saved": "Saved as version {version}. Your PC will see it on its next pass; confirm it there.",
        "profile_stale": "While you were editing, another version arrived. Check what is there now and save again.",
        "profile_errors": {
            "mode": "Choose where it works.", "payment": "Choose how it is paid.",
            "monthly": "The monthly cap is a number between 0 and 100,000.",
            "free_limit": "Free or in your PC, the monthly cap is 0.",
            "local_free": "In your PC the engine is free: choose «Free».",
            "frequency": "Choose when it works.", "night": "Night hours go from 0 to 24, the first one earlier.",
            "provider": "Choose a provider from the list.", "model": "A model's name only has letters, digits and "
            ". _ : / @ -, without spaces.",
            "price": "Prices are numbers between 0 and 10,000.",
            "local_price": "A model in your PC has no price: leave it at 0.",
            "free_price": "Free, cloud models must have price 0.",
            "limit": "A model's limits are positive whole numbers.",
            "effort": "Choose a reasoning effort from the list.",
            "local_mode": "In your PC, every role uses Ollama.",
            "cloud_mode": "In the cloud, no role uses Ollama.",
            "hybrid_mode": "Mixed needs at least one role in your PC and another in the cloud.",
            "shape": "The request does not have the expected shape.",
        },
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _number(value, low: float, high: float, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Refused(code)
    if not low <= value <= high:
        raise Refused(code)
    return value


def validate(policy) -> Optional[dict]:
    """The policy as the page keeps it, or Refused(code). None is the usual configuration, without a profile."""
    if policy is None:
        return None
    if not isinstance(policy, dict) or set(policy) - {"mode", "payment", "monthly_limit_eur", "frequency",
                                                       "night_hours", "fallback", "routes"}:
        raise Refused("shape")
    mode, payment = policy.get("mode"), policy.get("payment")
    if mode not in MODES:
        raise Refused("mode")
    if payment not in PAYMENTS:
        raise Refused("payment")
    limit = _number(policy.get("monthly_limit_eur"), 0, 100000, "monthly")
    if (payment == "free" or mode == "local") and limit != 0:
        raise Refused("free_limit")
    if mode == "local" and payment != "free":
        raise Refused("local_free")
    if policy.get("frequency") not in FREQUENCIES:
        raise Refused("frequency")
    hours = policy.get("night_hours", [4, 8])
    if (not isinstance(hours, list) or len(hours) != 2 or any(type(h) is not int for h in hours)
            or not 0 <= hours[0] < hours[1] <= 24):
        raise Refused("night")
    if policy.get("fallback", False) is not False:
        raise Refused("shape")  # no fallback in this phase
    routes = policy.get("routes")
    if not isinstance(routes, dict) or set(routes) != set(ROLES):
        raise Refused("shape")
    kept, local = {}, set()
    for role in ROLES:
        if not isinstance(routes[role], list) or len(routes[role]) != 1 or not isinstance(routes[role][0], dict):
            raise Refused("shape")
        route = routes[role][0]
        if set(route) - {"provider", "model", "price_in", "price_out", "max_input_chars", "max_output", "timeout",
                         "reasoning_effort"}:
            raise Refused("shape")
        if route.get("provider") not in CATALOG:
            raise Refused("provider")
        if not isinstance(route.get("model"), str) or not MODEL.fullmatch(route["model"]):
            raise Refused("model")
        prices = [_number(route.get(key), 0, 10000, "price") for key in ("price_in", "price_out")]
        here = CATALOG[route["provider"]][1]
        if here and any(prices):
            raise Refused("local_price")
        if payment == "free" and not here and any(prices):
            raise Refused("free_price")
        for key, (low, high) in LIMITS.items():
            if key == "timeout" and key not in route:
                continue
            if type(route.get(key)) is not int or not low <= route[key] <= high:
                raise Refused("limit")
        if route.get("reasoning_effort", "") not in EFFORTS:
            raise Refused("effort")
        local.add(here)
        kept[role] = [{key: route[key] for key in route if not (key == "reasoning_effort" and not route[key])}]
    if mode == "local" and local != {True}:
        raise Refused("local_mode")
    if mode == "cloud" and local != {False}:
        raise Refused("cloud_mode")
    if mode == "hybrid" and local != {True, False}:
        raise Refused("hybrid_mode")
    found = {"mode": mode, "payment": payment, "monthly_limit_eur": limit, "frequency": policy["frequency"],
             "fallback": False, "routes": kept}
    if policy["frequency"] == "night":
        found["night_hours"] = list(hours)
    return found


def state(data: dict) -> dict:
    found = data.get("profile")
    if not isinstance(found, dict):
        found = {"requested": None, "report": None}
        data["profile"] = found
    return found


def current_version(data: dict) -> int:
    asked = state(data)["requested"]
    return int(asked["version"]) if asked else 0


def request(data: dict, policy, made_from: int) -> int:
    """Keeps a new version of the request. made_from is the version the form showed: if another arrived meanwhile,
    nothing is kept (Refused("stale"))."""
    if made_from != current_version(data):
        raise Refused("stale")
    kept = validate(policy)
    version = current_version(data) + 1
    state(data)["requested"] = {"version": version, "policy": kept, "at": _now()}
    return version


def for_engine(data: dict) -> str:
    asked = state(data)["requested"]
    if not asked:
        return json.dumps({"version": 0, "policy": None, "at": None})
    return json.dumps(asked, ensure_ascii=False)


def _flag(value) -> bool:
    if not isinstance(value, bool):
        raise Refused("Not kept: authorized and paused must be true or false.")
    return value


def _money(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return 0.0
    return round(min(float(value), 1_000_000.0), 4)


def report(data: dict, app: Optional[str], given) -> str:
    """What the engine says it applied and how it stands. It cannot ask for anything: it only tells."""
    if not isinstance(given, dict):
        raise Refused("Not kept: state must be a JSON object.")
    asked = current_version(data)
    version = given.get("applied_version")
    if version is not None and (type(version) is not int or not 0 < version <= asked):
        raise Refused("Not kept: applied_version is not a version this page asked for.")
    status = given.get("status", "applied")
    if status not in STATUSES:
        raise Refused("Not kept: status is applied or declined.")
    declined = given.get("declined_version")
    if declined is not None and (type(declined) is not int or not 0 < declined <= asked):
        raise Refused("Not kept: declined_version is not a version this page asked for.")
    mode = given.get("mode")
    if mode not in MODES + ("legacy",):
        raise Refused("Not kept: mode is local, cloud, hybrid or legacy.")
    state(data)["report"] = {
        "applied_version": version, "status": status, "declined_version": declined,
        "reason": _clean(given.get("reason"), 300, "reason"), "mode": mode,
        "payment": given.get("payment") if given.get("payment") in PAYMENTS else None,
        "frequency": given.get("frequency") if given.get("frequency") in FREQUENCIES else None,
        "authorized": _flag(given.get("authorized")), "paused": _flag(given.get("paused")),
        "spent_today_eur": _money(given.get("spent_today_eur")), "cap_today_eur": _money(given.get("cap_today_eur")),
        "spent_month_eur": _money(given.get("spent_month_eur")),
        "monthly_limit_eur": _money(given.get("monthly_limit_eur")),
        "at": _now(), "by": str(app or "")[:120]}
    return json.dumps({"requested_version": asked})


# --- the page --------------------------------------------------------------------------------------------------------

def _date(at: Optional[str]) -> str:
    try:
        return datetime.fromisoformat(str(at)).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return str(at or "")[:16]


def _parse_number(text: str):
    text = str(text or "").strip().replace(",", ".")
    if not text:
        return 0
    try:
        value = float(text)
    except ValueError:
        return float("nan")
    return int(value) if value.is_integer() else value


def _parse_int(text: str):
    value = _parse_number(text)
    return value if type(value) is int else -1


def from_form(form) -> Optional[dict]:
    """The policy the page's form describes (validate() still decides), or None to go back to the usual setup."""
    get = lambda name, default="": str(form.get(name, default) or "").strip()  # noqa: E731
    if get("what") == "legacy":
        return None
    common = {"provider": get("provider"), "model": get("model"), "price_in": _parse_number(get("price_in")),
              "price_out": _parse_number(get("price_out")), "max_input_chars": _parse_int(get("max_input_chars")),
              "max_output": _parse_int(get("max_output"))}
    if get("timeout"):
        common["timeout"] = _parse_int(get("timeout"))
    if get("reasoning_effort"):
        common["reasoning_effort"] = get("reasoning_effort")
    routes = {}
    for role in ROLES:
        route = dict(common)
        if get(f"{role}_provider"):
            route.update(provider=get(f"{role}_provider"), model=get(f"{role}_model"),
                         price_in=_parse_number(get(f"{role}_price_in")),
                         price_out=_parse_number(get(f"{role}_price_out")))
        routes[role] = [route]
    policy = {"mode": get("mode"), "payment": get("payment"), "monthly_limit_eur": _parse_number(
        get("monthly_limit_eur")), "frequency": get("frequency"), "fallback": False, "routes": routes}
    if get("frequency") == "night":
        policy["night_hours"] = [_parse_int(get("night_from", "4")), _parse_int(get("night_until", "8"))]
    return policy


def _options(chosen: str, items) -> str:
    e = html.escape
    return "".join(f'<option value="{e(value)}"{" selected" if value == chosen else ""}>{e(label)}</option>'
                   for value, label in items)


def _quiet_since(told: Optional[dict], now: Optional[datetime] = None) -> Optional[str]:
    """When the PC last told the page how it stands, if that is over INACTIVE_HOURS ago: it reports on every hourly
    tick, paused or not, so a silence that long means the engine is not running (the PC off, asleep or offline)."""
    try:
        at = datetime.fromisoformat(str((told or {}).get("at")))
    except ValueError:
        return None
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    if (now or datetime.now(timezone.utc)) - at > timedelta(hours=INACTIVE_HOURS):
        return told["at"]
    return None


def _status(t: dict, data: dict, now: Optional[datetime] = None) -> str:
    e = html.escape
    found = state(data)
    asked, told = found["requested"], found["report"]
    lines = []
    if not told:
        lines.append(t["profile_no_report"])
    else:
        if told["status"] == "declined" and told["declined_version"]:
            lines.append(t["profile_declined"].format(version=told["declined_version"], reason=told["reason"] or "—"))
        if told["applied_version"]:
            lines.append(t["profile_applied"].format(version=told["applied_version"], at=_date(told["at"])))
        else:
            lines.append(t["profile_applied_local"])
        if told["mode"] == "legacy":
            lines.append(t["profile_legacy_used"])
        else:
            lines.append(f'{t["profile_mode"]}: {t["profile_modes"][told["mode"]]}' + (
                f' · {t["profile_payments"][told["payment"]]}' if told["payment"] else ""))
        lines.append(t["profile_authorized"][told["authorized"]])
        lines.append(t["profile_paused"][told["paused"]])
        limit = t["profile_spent_limit"].format(limit=f'{told["monthly_limit_eur"]:.2f}') \
            if told["monthly_limit_eur"] else ""
        lines.append(t["profile_spent"].format(today=f'{told["spent_today_eur"]:.3f}', cap=f'{told["cap_today_eur"]:.2f}',
                                               month=f'{told["spent_month_eur"]:.3f}', limit=limit))
        lines.append(t["profile_reported"].format(at=_date(told["at"]), by=told["by"] or "—"))
    waiting = asked and (not told or (told["applied_version"] or 0) < asked["version"]) and not (
        told and told["status"] == "declined" and told["declined_version"] == asked["version"])
    pc = "".join(f"<p class=\"meta\">{e(line)}</p>" for line in lines)
    quiet = _quiet_since(told, now) if told else None
    if quiet:
        pc = f'<p class="error" role="status">{e(t["profile_inactive"].format(at=_date(quiet)))}</p>' + pc
    if waiting:
        pc += f'<p class="ok" role="status">{e(t["profile_waiting"].format(version=asked["version"]))}</p>'
    if not asked:
        mine = f'<p class="meta">{e(t["profile_none_asked"])}</p>'
    else:
        mine = f'<p class="meta">{e(t["profile_version"].format(version=asked["version"], at=_date(asked["at"])))}</p>'
        if asked["policy"] is None:
            mine += f'<p class="meta">{e(t["profile_legacy_asked"])}</p>'
        else:
            policy = asked["policy"]
            models = {f'{CATALOG[r[0]["provider"]][0]} · {r[0]["model"]}' for r in policy["routes"].values()}
            mine += (f'<p class="meta">{e(t["profile_modes"][policy["mode"]])} · '
                     f'{e(t["profile_payments"][policy["payment"]])} · '
                     f'{e(t["profile_frequencies"][policy["frequency"]])}</p>'
                     f'<p class="meta">{e("; ".join(sorted(models)))}</p>')
    return (f'<div class="memo"><div><h3>{t["profile_pc"]}</h3>{pc}</div></div>'
            f'<div class="memo"><div><h3>{t["profile_asked"]}</h3>{mine}</div></div>')


def _route_fields(t: dict, prefix: str, route: dict, *, optional: bool) -> str:
    e = html.escape
    providers = ([("", t["profile_same"])] if optional else []) + [(key, label) for key, (label, _) in CATALOG.items()]
    name = lambda field: f"{prefix}{field}"  # noqa: E731
    chosen = route.get("provider", "") if route else ""
    value = lambda field: e(str(route.get(field, ""))) if route else ""  # noqa: E731
    return (f'<label for="{name("provider")}">{t["profile_provider"]}</label>'
            f'<select id="{name("provider")}" name="{name("provider")}">{_options(chosen, providers)}</select>'
            f'<label for="{name("model")}">{t["profile_model"]}</label>'
            f'<input id="{name("model")}" name="{name("model")}" value="{value("model")}" maxlength="200">'
            f'<label for="{name("price_in")}">{t["profile_price_in"]}</label>'
            f'<input id="{name("price_in")}" name="{name("price_in")}" inputmode="decimal" value="{value("price_in")}">'
            f'<label for="{name("price_out")}">{t["profile_price_out"]}</label>'
            f'<input id="{name("price_out")}" name="{name("price_out")}" inputmode="decimal" '
            f'value="{value("price_out")}">')


def body(t: dict, data: dict, csrf: str, hidden_fields: Callable[..., str], *, message: str = "",
         error: str = "", shown: Optional[dict] = None) -> str:
    """The page: what the PC uses and what is asked, and the form for a new request. shown keeps what the person
    typed when a save was refused, so nothing is lost."""
    e = html.escape
    asked = state(data)["requested"]
    policy = shown or (asked["policy"] if asked and asked["policy"] else DEFAULT_POLICY)
    common = policy["routes"]["observer"][0]
    differs = {role: policy["routes"][role][0] for role in ROLES if policy["routes"][role][0] != common}
    hours = policy.get("night_hours", [4, 8])
    radios = lambda field, chosen, items: "".join(  # noqa: E731
        f'<label class="meta"><input type="radio" name="{field}" value="{key}"{" checked" if key == chosen else ""}> '
        f'{e(label)}</label><br>' for key, label in items.items())
    efforts = [("", t["profile_effort_default"])] + [(x, x) for x in EFFORTS if x]
    per_role = "".join(
        f'<fieldset><legend>{t["profile_roles"][role]}</legend>'
        + _route_fields(t, f"{role}_", differs.get(role, {}), optional=True) + "</fieldset>" for role in ROLES)
    form = (
        f'<form method="post" action="/memory">{hidden_fields(csrf=csrf, version=str(current_version(data)))}'
        f'<h3>{t["profile_mode"]}</h3>{radios("mode", policy["mode"], t["profile_modes"])}'
        f'<h3>{t["profile_payment"]}</h3>{radios("payment", policy["payment"], t["profile_payments"])}'
        f'<label for="monthly">{t["profile_monthly"]}</label>'
        f'<input id="monthly" name="monthly_limit_eur" inputmode="decimal" value="{e(str(policy["monthly_limit_eur"]))}">'
        f'<h3>{t["profile_frequency"]}</h3>{radios("frequency", policy["frequency"], t["profile_frequencies"])}'
        f'<p class="meta">{t["profile_night"]} <input name="night_from" size="2" value="{hours[0]}" '
        f'aria-label="{t["profile_night"]}"> {t["profile_night_to"]} <input name="night_until" size="2" '
        f'value="{hours[1]}" aria-label="{t["profile_night_to"]}"></p>'
        f'<h3>{t["profile_route"]}</h3>' + _route_fields(t, "", common, optional=False)
        + f'<details><summary>{t["profile_more"]}</summary>'
        f'<label for="ctx">{t["profile_context"]}</label><input id="ctx" name="max_input_chars" '
        f'value="{e(str(common.get("max_input_chars", "")))}">'
        f'<label for="out">{t["profile_output"]}</label><input id="out" name="max_output" '
        f'value="{e(str(common.get("max_output", "")))}">'
        f'<label for="wait">{t["profile_timeout"]}</label><input id="wait" name="timeout" '
        f'value="{e(str(common.get("timeout", "")))}">'
        f'<label for="effort">{t["profile_effort"]}</label><select id="effort" name="reasoning_effort">'
        f'{_options(common.get("reasoning_effort", ""), efforts)}</select></details>'
        f'<details{" open" if differs else ""}><summary>{t["profile_per_role"]}</summary>{per_role}</details>'
        f'<p class="meta">{t["profile_no_fallback"]}</p>'
        f'<div class="actions"><button type="submit" name="action" value="cognition_profile_save">'
        f'{t["profile_save"]}</button></div></form>'
        f'<form method="post" action="/memory">{hidden_fields(csrf=csrf, version=str(current_version(data)), what="legacy")}'
        f'<div class="actions"><button class="quiet" type="submit" name="action" value="cognition_profile_save">'
        f'{t["profile_legacy"]}</button></div></form>')
    return "".join([f'<p class="ok" role="status">{e(message)}</p>' if message else "",
                    f'<p class="error" role="alert">{e(error)}</p>' if error else "",
                    f'<p class="note">{t["profile_note"]}</p>', _status(t, data), form])


def error_text(t: dict, refused: Refused) -> str:
    code = str(refused)
    if code == "stale":
        return t["profile_stale"]
    return t["profile_errors"].get(code, t["profile_errors"]["shape"])
