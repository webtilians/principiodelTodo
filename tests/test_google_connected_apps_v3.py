"""Live Google profile integration tests (server dependencies required)."""
import base64
import hashlib
import json
from urllib.parse import parse_qs, urlparse
import pytest
from src.infinito3 import remote_google as google
CALLBACK = "https://oauth-redirect.googleusercontent.com/r/infinito-test"
pytest.importorskip("mcp.server.mcpserver")
@pytest.fixture
def live(monkeypatch, request):
    pytest.importorskip("mcp.server.mcpserver")
    monkeypatch.setenv("INFINITO_GOOGLE_CONNECTED_APPS", "1")
    monkeypatch.setenv("INFINITO_GOOGLE_REDIRECT_URIS", json.dumps([CALLBACK]))
    monkeypatch.setenv("INFINITO_GOOGLE_VERIFICATION_TOKENS", '["test-challenge"]')
    return request.getfixturevalue("server")


from tests.test_remote_accounts_v3 import server, sign_in_page, app_session


def rpc(http, base, path, token, method, params=None):
    return http.post(base + path, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
                     headers={"authorization": "Bearer " + token, "accept": "application/json, text/event-stream",
                              "mcp-protocol-version": "2025-11-25"})


def google_sign_in(http, base, resource=None):
    verifier = "v" * 64
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    registration = http.post(base + "/register", json={"client_name": "Prueba Gemini",
        "redirect_uris": [CALLBACK], "token_endpoint_auth_method": "none"}).json()
    params = {"client_id": registration["client_id"], "response_type": "code", "redirect_uri": CALLBACK,
              "code_challenge": challenge, "code_challenge_method": "S256", "scope": "memory"}
    if resource is not None:
        params["resource"] = resource
    from urllib.parse import urlencode
    authorize = base + "/authorize?" + urlencode(params)
    answer, _ = sign_in_page(base, str(authorize), mode="signin", name="ana")
    assert answer.status_code == 303, answer.text
    code = parse_qs(urlparse(answer.headers["location"]).query)["code"][0]
    response = http.post(base + "/token", data={"grant_type": "authorization_code",
        "client_id": registration["client_id"], "redirect_uri": CALLBACK, "code": code, "code_verifier": verifier})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def test_google_profile_shares_memory_but_not_permissions(live):
    http = pytest.importorskip("httpx2")
    base, _, _ = live
    [stored], _, standard = app_session(base, [("remember", {"statement": "Mi proyecto se llama Horizonte."})],
                                           mode="signup")
    assert stored.startswith("Remembered")
    proof = http.get(base + google.VERIFICATION_PATH)
    assert proof.status_code == 200 and proof.json() == {"verification_tokens": ["test-challenge"]}
    unauth = http.post(base + google.PATH, json={})
    assert unauth.status_code == 401 and google.RESOURCE_METADATA in unauth.headers["www-authenticate"]
    assert http.get(base + google.RESOURCE_METADATA).json()["resource"] == base + google.PATH

    token = google_sign_in(http, base)
    assert rpc(http, base, "/mcp", token, "tools/list").status_code == 401
    assert rpc(http, base, google.PATH, standard.tokens.access_token, "tools/list").status_code == 401
    hello = rpc(http, base, google.PATH, token, "initialize", {"protocolVersion": "2025-11-25",
                "capabilities": {}, "clientInfo": {"name": "Google", "version": "1"}})
    assert hello.status_code == 200
    assert hello.json()["result"]["protocolVersion"] == "2025-11-25"
    tools = rpc(http, base, google.PATH, token, "tools/list").json()["result"]["tools"]
    assert {item["name"] for item in tools} == {"recall", "get_memory", "remember"}
    found = rpc(http, base, google.PATH, token, "tools/call",
                {"name": "recall", "arguments": {"query": "Horizonte"}})
    assert "Horizonte" in found.text and "The user's own guidelines" not in found.text
    blocked = rpc(http, base, google.PATH, token, "tools/call", {"name": "vault_list", "arguments": {}})
    assert blocked.json().get("error") or blocked.json()["result"].get("isError")
    saved = rpc(http, base, google.PATH, token, "tools/call",
                {"name": "remember", "arguments": {"statement": "Mi color favorito es el turquesa."}})
    assert "Remembered" in saved.text
    listed = rpc(http, base, "/mcp", standard.tokens.access_token, "tools/call",
                 {"name": "list_memories", "arguments": {}})
    assert "turquesa" in listed.text
