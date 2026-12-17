import json
from unittest.mock import patch

import pytest

from src.infinito3 import postzen, postzen_publish as pub, remote_social as social

STATE = dict(infinito_memories="accounts", infinito_person="owner", infinito_client="client")
VIDEO = "https://cdn.example.org/demo.mp4"
ARGS = ("profile", ["youtube:channel"], "Demo", [VIDEO])


@pytest.fixture
def api(monkeypatch):
    for name, value in {"INFINITO_POSTZEN_OWNER": "owner", "INFINITO_POSTZEN_CLIENT": "client",
                        "POSTZEN_PROFILE_ID": "profile", "POSTZEN_API_KEY": "fake"}.items():
        monkeypatch.setenv(name, value)
    with patch.object(postzen, "_request") as request:
        yield request


def accounts():
    return {"accounts": [{"profileId": "profile", "platform": platform, "_id": account,
                          "status": "connected", "isActive": True}
                         for platform, account in [("youtube", "channel"), ("linkedin", "company")]]}


def test_read_connected_accounts(api):
    api.return_value = accounts()
    assert json.loads(social.read(STATE))["accounts"] == {"channel": "youtube", "company": "linkedin"}
    api.assert_called_once_with("/v1/accounts?profileId=profile&status=connected")


@pytest.mark.parametrize("override", [dict(infinito_memories="private"), dict(infinito_client="another"),
                                      dict(infinito_person="someone"), dict(infinito_client=None)])
def test_deny_other_identities(api, override):
    assert "unavailable" in social.read(STATE | override)
    api.assert_not_called()


def test_no_implicit_access_or_writes(api, monkeypatch):
    assert "No writes" in social.read(STATE, "publish")
    monkeypatch.setenv("POSTZEN_PROFILE_ID", "all")
    assert "failed" in social.read(STATE)
    monkeypatch.delenv("INFINITO_POSTZEN_CLIENT")
    assert not social.enabled()
    assert "unavailable" in social.read(STATE)
    api.assert_not_called()


@pytest.mark.parametrize("action,path", [("history", "posts"), ("analytics", "analytics")])
def test_read_only_reports(api, action, path):
    api.return_value = {"posts": [], "overview": {"totals": {"likes": 2}}}
    assert json.loads(social.read(STATE, action))["posts"] == []
    api.assert_called_once_with(f"/v1/{path}?profileId=profile&page=1&limit=20")


def test_youtube_confirmation_and_delivery(api):
    body, digest = pub.plan(*ARGS, when="now", title="Vídeo")
    target = json.loads(body)["platforms"][0]
    assert target["settings"] == {"title": "Vídeo", "privacyStatus": "private"}
    for change in (dict(title="Otro"), dict(title="Vídeo", privacy="public")):
        with pytest.raises(postzen.PostZenError):
            pub.deliver(*ARGS, when="now", confirmation=digest, **change)
    api.assert_not_called()
    api.side_effect = [accounts(), {"post": {"_id": "p", "status": "publishing", "platforms": [
        {"platform": "youtube", "accountId": {"_id": "channel"}}]}}]
    assert pub.deliver(*ARGS, when="now", title="Vídeo", confirmation=digest)["status"] == "publishing"
    api.assert_called_with("/v1/posts", body, digest)


@pytest.mark.parametrize("media,title", [([], "Title"), ([VIDEO, VIDEO + ".mp4"], "Title"),
                                         (["https://cdn.example.org/a.jpg"], "Title"), ([VIDEO], None),
                                         ([VIDEO], "PIN: 1234"), ([VIDEO], "a" * 101)])
def test_invalid_video(api, media, title):
    with pytest.raises(postzen.PostZenError):
        pub.plan(*ARGS[:3], media, when="now", title=title)
    api.assert_not_called()


def test_no_accidental_public_mirror(api):
    args = ("profile", ["youtube:channel", "linkedin:company"], "Demo", [VIDEO])
    with pytest.raises(postzen.PostZenError):
        pub.plan(*args, when="now", title="Title")
    body, _ = pub.plan(*args, when="now", title="Title", privacy="public")
    assert len(json.loads(body)["platforms"]) == 2
    api.assert_not_called()
