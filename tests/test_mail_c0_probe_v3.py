"""Phase C0 of the mail dossier (scripts/mail_c0_probe.py): it asks for the least, prints only counts and calls only
Microsoft Graph. No network here: Graph is a stand-in."""
import base64
import hashlib
import importlib.util
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "mail_c0_probe.py"
spec = importlib.util.spec_from_file_location("mail_c0_probe", PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

MESSAGES = [
    {"id": "AAMk1", "conversationId": "c1", "from": {"emailAddress": {"name": "Ana Secreta", "address": "ana@ejemplo.es"}},
     "subject": "ASUNTO-QUE-NO-DEBE-SALIR", "receivedDateTime": "2026-12-02T09:00:00Z",
     "inferenceClassification": "focused", "isRead": False, "flag": {"flagStatus": "notFlagged"}, "parentFolderId": "f"},
    {"id": "AAMk2", "conversationId": "c2", "from": {"emailAddress": {"name": "Boletín", "address": "noreply@x.es"}},
     "subject": "", "receivedDateTime": "2026-12-01T09:00:00Z", "inferenceClassification": "other", "isRead": True,
     "flag": {"flagStatus": "flagged"}, "parentFolderId": "f"},
]


def test_it_asks_for_the_least_with_pkce():
    verifier, challenge = probe.pkce()
    assert 43 <= len(verifier) <= 128
    assert challenge == base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    url = probe.authorize_url("common", "app-id", "http://localhost:5555", challenge, "st")
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    assert url.startswith("https://login.microsoftonline.com/common/oauth2/v2.0/authorize?")
    assert query["scope"] == "offline_access Mail.ReadBasic"  # no Mail.Read, nothing that writes
    assert query["code_challenge_method"] == "S256" and query["code_challenge"] == challenge
    assert query["redirect_uri"] == "http://localhost:5555" and query["state"] == "st"


def test_it_prints_counts_and_never_a_subject_or_a_sender(monkeypatch):
    calls = []

    def graph(token, path):
        calls.append(path)
        if path.startswith("/me/mailFolders/inbox/messages?"):
            return 200, {"value": MESSAGES}, 0.1
        if path.startswith("/me/messages/"):
            return 200, {"id": "AAMk1"}, 0.1  # ReadBasic: no body comes
        if path.startswith("/me/mailFolders/inbox/messages/delta"):
            return 200, {"value": MESSAGES, "@odata.deltaLink": probe.GRAPH + "/me/mailFolders/inbox/messages/delta?t=1"}, 0.2
        if path.startswith(probe.GRAPH + "/me/mailFolders/inbox/messages/delta?t="):
            return 200, {"value": []}, 0.05
        if path.startswith("/me/mailFolders/sentitems/messages"):
            return 200, {"value": [{"conversationId": "c1"}]}, 0.1
        raise AssertionError(path)

    monkeypatch.setattr(probe, "get", graph)
    lines = probe.report("token")
    text = "\n".join(lines)
    for never in ("ASUNTO-QUE-NO-DEBE-SALIR", "Ana Secreta", "ana@ejemplo.es", "noreply@x.es", "2026-12-02", "token"):
        assert never not in text
    assert "subject: 1 de 2" in text and "Prioritarios/Otros: {'focused': 1, 'other': 1}" in text
    assert "no llega, como debe" in text and "con deltaLink" in text and "0 cambios" in text
    assert "Elementos enviados: HTTP 200" in text
    assert all(call.startswith("/me/") or call.startswith(probe.GRAPH + "/me/") for call in calls)


def test_it_calls_only_microsoft_graph():
    with pytest.raises(PermissionError):
        probe.get("token", "https://evil.example/steal")
    with pytest.raises(PermissionError):
        probe.get("token", "https://graph.microsoft.com.evil.example/v1.0/me")


def test_the_sign_in_answer_comes_back_only_with_its_state():
    port, state = probe.free_port(), "the-state"
    got = {}
    waiting = threading.Thread(target=lambda: got.update(probe.wait_for_code(port, state, seconds=10)), daemon=True)
    waiting.start()
    time.sleep(0.3)
    for query in ({"code": "forged", "state": "another"}, {"code": "real-code", "state": state}):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/?{urllib.parse.urlencode(query)}", timeout=5).read()
        except OSError:
            pass
    waiting.join(timeout=10)
    assert got.get("code") == "real-code"
