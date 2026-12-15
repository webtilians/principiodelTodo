"""Versioned, least-privilege Google Connected Apps profile."""
import json
import os
from urllib.parse import urlsplit

PATH = "/mcp/google/v1"
VERIFICATION_PATH = "/.well-known/google-connected-apps"
RESOURCE_METADATA = "/.well-known/oauth-protected-resource" + PATH
GOOGLE_HOSTS = frozenset({"oauth-redirect.googleusercontent.com",
                         "oauth-redirect-sandbox.googleusercontent.com",
                         "oauth-redirect-test.googleusercontent.com"})


def enabled():
    return os.environ.get("INFINITO_GOOGLE_CONNECTED_APPS") == "1"


def _strings(name):
    value = json.loads(os.environ.get(name, "[]"))
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{name} must be a JSON array of nonempty strings")
    return value


def redirect_uris():
    """Only exact, console-provided Google callbacks, never wildcards."""
    values = _strings("INFINITO_GOOGLE_REDIRECT_URIS")
    for value in values:
        uri = urlsplit(value)
        if (uri.scheme != "https" or uri.netloc not in GOOGLE_HOSTS or uri.fragment or uri.query
                or not uri.path.startswith(("/r/", "/a/")) or len(uri.path) <= 3 or "*" in value):
            raise ValueError("Invalid Google OAuth callback")
    return frozenset(values)


def verification_tokens():
    return _strings("INFINITO_GOOGLE_VERIFICATION_TOKENS")


def audience(issuer, requested, redirect, callbacks):
    """Bind the grant even when Google omits resource; reject non-Google callbacks for v1."""
    target = issuer.rstrip("/") + PATH
    if redirect in callbacks:
        if requested not in (None, "", target):
            raise ValueError("Google OAuth resource mismatch")
        return target
    if requested == target:
        raise ValueError("Google OAuth callback required")
    return requested


def accepts_resource(issuer, resource, google):
    # Preserve the generic server's legacy resource behavior except for the dedicated audience.
    return (resource == issuer.rstrip("/") + PATH) == google


def data_status(answer):
    if answer.startswith("Not allowed:"):
        return "Not allowed by the account owner\u2019s app permissions."
    return answer


def recall_data(answer):
    """Drop the core's instructional preamble; stored records are data."""
    if answer.startswith("Memories about the user,"):
        first, _, records = answer.partition("\n")
        _, sep, coverage = first.partition(" Selected ")
        return ("Selected " + coverage + "\n" if sep else "") + records
    return data_status(answer)


def remember_status(answer):
    if answer.startswith("Not stored:"):
        return answer.split(". ", 1)[0].rstrip(".") + "."
    if answer.startswith("Remembered as "):
        return answer.split(".", 1)[0] + "."
    return data_status(answer)
