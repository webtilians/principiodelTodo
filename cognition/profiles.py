"""Opt-in inference profiles. Local configuration, never a cloud scheduler or billing service.

A route explicitly identifies an endpoint, model, environment variable and price ceiling.
No keys or memory contents belong in a profile. An absent profile retains the legacy
engine behavior. Cloud here means remote inference from this runner, not a hosted runner.
"""
import hashlib
import json
import math
import re
from urllib.parse import urlsplit

ROLES = ("observer", "investigator", "supervisor", "baseline")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ROUTE_KEYS = {"provider", "model", "base_url", "key_name", "price_in", "price_out",
              "max_input_chars", "max_output", "timeout", "reasoning_effort", "free_only"}


def is_local(route):
    if route.get("provider") != "openai":
        return False
    try:
        url = urlsplit(route.get("base_url", "https://api.openai.com/v1"))
        return (url.scheme == "http" and url.hostname in LOCAL_HOSTS
                and not (url.username or url.password or url.query or url.fragment))
    except ValueError:
        return False


def number(value, label, *, minimum=0, maximum=1000000):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected number")
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{label}: out of range")
    return value


def validate(profile):
    """Validate the entire profile before saving or executing; fail closed on unknown fields."""
    if not isinstance(profile, dict) or set(profile) - {
        "mode", "payment", "monthly_limit_eur", "frequency", "fallback", "routes", "night_hours"
    }:
        raise ValueError("invalid profile fields")
    mode, payment = profile.get("mode"), profile.get("payment")
    if mode not in ("local", "cloud", "hybrid"):
        raise ValueError("mode must be local, cloud or hybrid")
    if payment not in ("free", "byok", "managed"):
        raise ValueError("payment must be free, byok or managed")
    if payment == "managed":
        raise ValueError("managed billing is not available")
    limit = number(profile.get("monthly_limit_eur"), "monthly_limit_eur", maximum=100000)
    if (payment == "free" or mode == "local") and limit != 0:
        raise ValueError("free/local requires zero monthly API budget")
    if mode == "local" and payment != "free":
        raise ValueError("local mode uses free payment")
    if profile.get("frequency") not in ("daily", "night", "continuous"):
        raise ValueError("invalid frequency")
    if not isinstance(profile.get("fallback"), bool):
        raise ValueError("fallback must be boolean")
    hours = profile.get("night_hours", [4, 8])
    if (not isinstance(hours, list) or len(hours) != 2
            or any(type(h) is not int for h in hours)
            or not 0 <= hours[0] < hours[1] <= 24):
        raise ValueError("invalid night_hours")
    routes = profile.get("routes")
    if not isinstance(routes, dict) or set(routes) != set(ROLES):
        raise ValueError("provide routes for all four roles")
    localities = set()
    for role, candidates in routes.items():
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 4:
            raise ValueError(f"{role}: expected 1 to 4 routes")
        for route in candidates:
            if not isinstance(route, dict) or set(route) - ROUTE_KEYS:
                raise ValueError(f"{role}: invalid route fields")
            if route.get("provider") not in ("openai", "anthropic"):
                raise ValueError(f"{role}: unknown provider")
            if not isinstance(route.get("model"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,199}", route["model"]):
                raise ValueError(f"{role}: invalid model ID")
            if "key_name" in route and (not isinstance(route["key_name"], str)
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", route["key_name"])):
                raise ValueError(f"{role}: use an environment variable name, not a key")
            if route["provider"] == "anthropic" and ("base_url" in route or "key_name" in route):
                raise ValueError("Anthropic adapter uses its fixed endpoint and key name")
            url = urlsplit(route.get("base_url", "https://api.openai.com/v1"))
            _ = url.port  # reject invalid ports
            local = is_local(route)
            if not local and (url.scheme != "https" or not url.hostname or url.username
                              or url.password or url.query or url.fragment or url.hostname in LOCAL_HOSTS):
                raise ValueError(f"{role}: remote routes require HTTPS")
            localities.add(local)
            if (mode == "local" and not local) or (mode == "cloud" and local):
                raise ValueError(f"{role}: route conflicts with execution mode")
            prices = [number(route.get(k), k) for k in ("price_in", "price_out")]
            if local and any(prices):
                raise ValueError("local route must have zero API price")
            if payment == "free" and not local and (any(prices) or route.get("free_only") is not True):
                raise ValueError("free remote routes require zero price and explicit free_only")
            if "free_only" in route and type(route["free_only"]) is not bool:
                raise ValueError("free_only must be boolean")
            for key in ("max_input_chars", "max_output"):
                if type(route.get(key)) is not int:
                    raise ValueError(f"{role}: {key} must be integer")
                number(route[key], key, minimum=1)
            if "timeout" in route:
                number(route["timeout"], "timeout", minimum=1, maximum=3600)
            if route.get("reasoning_effort") not in (None, "none", "low", "medium", "high", "xhigh", "max"):
                raise ValueError("invalid reasoning effort")
    if mode == "hybrid" and localities != {True, False}:
        raise ValueError("hybrid mode needs local and remote routes")
    return profile


def configure(conf):
    """Derive conservative common context limits; actual route and price are chosen per call."""
    profile = conf.get("execution_profile")
    if profile is None:
        return conf
    validate(profile)
    effective = dict(conf)
    effective["roles"] = {}
    for role, candidates in profile["routes"].items():
        active = candidates if profile["fallback"] else candidates[:1]
        effective["roles"][role] = {**active[0],
            "max_input_chars": min(r["max_input_chars"] for r in active),
            "max_output": min(r["max_output"] for r in active)}
    effective["night_hours"] = profile.get("night_hours", [4, 8]) if profile["frequency"] == "night" else None
    return effective


def candidates(conf, role):
    profile = conf.get("execution_profile")
    if profile is None:
        return [conf["roles"][role]]
    routes = profile["routes"][role]
    return routes if profile["fallback"] else routes[:1]


def price_config(conf, route):
    if conf.get("execution_profile") is None:
        return conf
    return {**conf, "prices_usd_per_million": {route["model"]: [route["price_in"], route["price_out"]]}}


def retryable(error):
    """Only definite rejections: no transport timeout or malformed response that could have been billed."""
    return str(error) in {"missing_api_key", "http_429", "http_402", "http_401"} or (
        str(error) == "http_403" and getattr(error, "detail", None) in {"insufficient_quota", "rate_limit_error"})


# The providers the memory page may name (src/infinito3/remote_cognition_profile.py has the same ids, and a test keeps
# them equal). Each one's endpoint and the environment variable of its key live here, on the PC, so nothing typed on
# the page can point the engine at another server or make it read another variable.
CATALOG = {
    "ollama": {"provider": "openai", "base_url": "http://127.0.0.1:11434/v1"},
    "anthropic": {"provider": "anthropic"},
    "openai": {"provider": "openai", "base_url": "https://api.openai.com/v1", "key_name": "OPENAI_API_KEY"},
    "deepseek": {"provider": "openai", "base_url": "https://api.deepseek.com/v1", "key_name": "DEEPSEEK_API_KEY"},
    "gemini": {"provider": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "key_name": "GEMINI_API_KEY"},
    "openrouter": {"provider": "openai", "base_url": "https://openrouter.ai/api/v1", "key_name": "OPENROUTER_API_KEY"},
}


def from_policy(policy):
    """The page's policy (provider ids, models, prices and limits, one route per role) as this engine's profile,
    validated like any other. ValueError when it cannot be one."""
    if not isinstance(policy, dict) or not isinstance(policy.get("routes"), dict):
        raise ValueError("invalid policy")
    routes = {}
    for role in ROLES:
        wanted = policy["routes"].get(role)
        if not isinstance(wanted, list) or len(wanted) != 1 or not isinstance(wanted[0], dict):
            raise ValueError(f"{role}: expected one route")
        given = wanted[0]
        where = CATALOG.get(given.get("provider"))
        if where is None:
            raise ValueError(f"{role}: unknown provider")
        route = {**where, **{key: given.get(key) for key in ("model", "price_in", "price_out", "max_input_chars",
                                                            "max_output")}}
        for key in ("timeout", "reasoning_effort"):
            if key in given:
                route[key] = given[key]
        if policy.get("payment") == "free" and not is_local(route):
            route["free_only"] = True
        routes[role] = [route]
    profile = {key: policy[key] for key in ("mode", "payment", "monthly_limit_eur", "frequency", "fallback",
                                            "night_hours") if key in policy}
    profile["routes"] = routes
    return validate(profile)


def example():
    route = {"provider": "openai", "model": "qwen3.8-motor",
             "base_url": "http://127.0.0.1:11434/v1", "price_in": 0, "price_out": 0,
             "max_input_chars": 110000, "max_output": 12000, "timeout": 900}
    return {"mode": "local", "payment": "free", "monthly_limit_eur": 0,
            "frequency": "daily", "fallback": False,
            "routes": {role: [dict(route)] for role in ROLES}}


def authorization_fingerprint(conf):
    """Bind consent to the exact policy and cost assumptions, not a reusable boolean."""
    profile = conf.get("execution_profile")
    if profile is None:
        return None
    validate(profile)
    covered = {key: conf.get(key) for key in (
        "execution_profile", "budget_eur", "budget_eur_after", "usd_to_eur",
        "chars_per_token", "server")}
    encoded = json.dumps(covered, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def authorized(conf):
    if not conf.get("live_authorized"):
        return False
    try:
        expected = authorization_fingerprint(conf)
    except (ValueError, TypeError, AttributeError, OverflowError):
        return False
    return conf.get("profile_authorization") == expected
