"""Phase C0 of the mail dossier for Gmail (scripts/mail_c0_probe_gmail.py): the least permission, only counts printed,
only the Gmail API called and the client file never shown. No network here: Gmail is a stand-in."""
import importlib.util
import json
import sys
import urllib.parse
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "mail_c0_probe_gmail.py"
spec = importlib.util.spec_from_file_location("mail_c0_probe_gmail", PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

MESSAGES = {
    "m1": {"id": "m1", "threadId": "t1", "labelIds": ["INBOX", "CATEGORY_PERSONAL", "UNREAD"],
           "payload": {"headers": [{"name": "From", "value": "Ana Secreta <ana@ejemplo.es>"},
                                   {"name": "Subject", "value": "ASUNTO-QUE-NO-DEBE-SALIR"},
                                   {"name": "Date", "value": "Wed, 2 Dec 2026 09:00:00 +0100"}]}},
    "m2": {"id": "m2", "threadId": "t2", "labelIds": ["INBOX", "CATEGORY_PROMOTIONS"],
           "payload": {"headers": [{"name": "From", "value": "Tienda <noreply@tienda.es>"},
                                   {"name": "Date", "value": "Tue, 1 Dec 2026 09:00:00 +0100"}]}},
}


def test_it_asks_only_for_the_headers_with_pkce():
    url = probe.authorize_url("app-id", "http://127.0.0.1:5555", "challenge", "st")
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert query["scope"] == "https://www.googleapis.com/auth/gmail.metadata"  # never readonly, modify or send
    assert query["code_challenge_method"] == "S256" and query["redirect_uri"] == "http://127.0.0.1:5555"


def test_the_client_file_is_read_and_never_shown(tmp_path, capsys):
    good = tmp_path / "client.json"
    good.write_text(json.dumps({"installed": {"client_id": "123.apps.googleusercontent.com",
                                              "client_secret": "GOCSPX-NO-DEBE-SALIR"}}), encoding="utf-8")
    assert probe.read_client(good) == ("123.apps.googleusercontent.com", "GOCSPX-NO-DEBE-SALIR")
    web = tmp_path / "web.json"
    web.write_text(json.dumps({"web": {"client_id": "x"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        probe.read_client(web)  # a web client is not the desktop one the dossier asks for
    assert probe.main(["--client-file", str(web)]) == 1
    assert "GOCSPX" not in capsys.readouterr().out


def test_it_prints_counts_and_never_a_sender_or_a_subject(monkeypatch):
    calls = []

    def gmail(token, path):
        calls.append(path)
        if path == "/profile":
            return 200, {"emailAddress": "persona@gmail.com", "historyId": "999"}, 0.1
        if path.startswith("/messages?labelIds=INBOX&labelIds=CATEGORY_PERSONAL"):
            return 200, {"messages": [{"id": "m1", "threadId": "t1"}]}, 0.1
        if path.startswith("/messages?labelIds=INBOX"):
            return 200, {"messages": [{"id": "m1", "threadId": "t1"}, {"id": "m2", "threadId": "t2"}]}, 0.1
        if path.startswith("/messages?q="):
            return 403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}, 0.1
        if "format=full" in path:
            return 403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}, 0.1
        if path.startswith("/messages/"):
            return 200, MESSAGES[path.split("/")[2].split("?")[0]], 0.1
        if path.startswith("/history?startHistoryId=999"):
            return 200, {"historyId": "1000"}, 0.2
        if path.startswith("/threads/t1"):
            return 200, {"messages": [{"labelIds": ["INBOX"]}, {"labelIds": ["SENT"]}]}, 0.1
        raise AssertionError(path)

    monkeypatch.setattr(probe, "get", gmail)
    text = "\n".join(probe.report("token"))
    for never in ("Ana Secreta", "ana@ejemplo.es", "ASUNTO-QUE-NO-DEBE-SALIR", "noreply@tienda.es", "persona@gmail.com",
                  "Dec 2026", "token"):
        assert never not in text
    assert "From: 2 de 2" in text and "Subject: 1 de 2" in text and "Date: 2 de 2" in text
    assert "'CATEGORY_PERSONAL': 1" in text and "'CATEGORY_PROMOTIONS': 1" in text
    assert "Con cuerpo en format=metadata: 0" in text and "rechazado, como debe" in text
    assert "1 con SENT" in text and "rechazado, como dice Google" in text and "con historyId nuevo" in text
    assert all(call.startswith("/") and "://" not in call for call in calls)


def test_it_calls_only_the_gmail_api():
    with pytest.raises(PermissionError):
        probe.get("token", "https://evil.example/steal")
    with pytest.raises(PermissionError):
        probe.get("token", "/../../../evil?u=https://evil.example")
