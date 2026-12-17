import json
from unittest.mock import Mock, patch

import pytest

from src.infinito3 import CognitiveEngine, CognitiveLoop, InMemoryMemoryStore, RecordingLLMAdapter
from src.infinito3 import postzen_publish as p

MEDIA = "https://cdn.example.org/pic.jpg"
ARGS = ("demo", ["linkedin:a", "instagram:b"], "Málaga", [MEDIA])
LATER = "2099-01-02T10:00:00+01:00"
UTC = "2099-01-02T09:00:00Z"


@pytest.fixture
def api():
    with patch.object(p.postzen, "_request") as request:
        yield request


def accounts():
    return {"accounts": [{"_id": account, "profileId": "demo", "isActive": True,
                          "platform": platform, "status": "connected"}
                         for platform, account in [("linkedin", "a"), ("instagram", "b")]]}


def post(status):
    return {"_id": "id", "status": status, "platforms": [
        {"platform": "linkedin", "accountId": {"_id": "a"}}, {"platform": "instagram", "accountId": "b"}]}


@pytest.mark.parametrize("when,status", [("now", "published"), ("now", "publishing"), (LATER, "scheduled")])
@pytest.mark.parametrize("field", ["post", "existingPost"])
def test_delivery(api, when, status, field):
    body, digest = p.plan(*ARGS, when=when)
    api.assert_not_called()
    data = post(status)
    if when == LATER:
        data["scheduledFor"] = UTC
    api.side_effect = [accounts(), {field: data}]
    assert p.deliver(*ARGS, when=when, confirmation=digest) == {
        "postId": "id", "status": status, "replay": field == "existingPost"}
    assert api.call_count == 2
    api.assert_called_with("/v1/posts", body, digest)
    expected = {"publishNow": True} if when == "now" else {"scheduledFor": UTC}
    assert json.loads(body) == dict(expected, content="Málaga", mediaItems=[{"url": MEDIA}], platforms=[
        {"platform": "instagram", "accountId": "b"}, {"platform": "linkedin", "accountId": "a"}])


@pytest.mark.parametrize("when", [None, "2099-01-02T10:00", "2000-01-01T10:00Z", "tomorrow"])
def test_schedule_never_falls_back_to_now(api, when):
    with pytest.raises(p.PostZenError):
        p.plan(*ARGS, when=when)
    api.assert_not_called()


@pytest.mark.parametrize("urls", [[], [MEDIA, MEDIA], ["https://localhost/a"], ["http://cdn.example.org/a"],
                                  ["https://user:pass@example.org/a"], ["https://127.0.0.1/a"],
                                  [MEDIA + "?token=secret"], [MEDIA + str(i) for i in range(11)]])
def test_bad_media(api, urls):
    with pytest.raises(p.PostZenError):
        p.plan(*ARGS[:3], urls, when="now")
    api.assert_not_called()


def test_confirmation_binding(api):
    _, digest = p.plan(*ARGS, when="now")
    for args, when in [(ARGS, LATER), (ARGS[:3] + ([MEDIA + "2"],), "now"),
                       (("other", *ARGS[1:]), "now"), (("demo", ["linkedin:a"], "Málaga", []), "now")]:
        with pytest.raises(p.PostZenError):
            p.deliver(*args, when=when, confirmation=digest)
    api.assert_not_called()


def test_disconnected(api):
    api.return_value = {"accounts": accounts()["accounts"][:1]}
    with pytest.raises(p.PostZenError):
        p.deliver(*ARGS, when="now", confirmation=p.plan(*ARGS, when="now")[1])
    assert api.call_count == 1


@pytest.mark.parametrize("reply", [{}, {"post": post("partially_failed")}, {"post": post("scheduled")},
                                   {"post": post("published") | {"platforms": []}}, p.PostZenError("timeout")])
def test_no_blind_retry(api, reply):
    api.side_effect = [accounts(), reply]
    with pytest.raises(p.PostZenError):
        p.deliver(*ARGS, when="now", confirmation=p.plan(*ARGS, when="now")[1])
    assert api.call_count == 2


def test_history(api):
    api.return_value = {"posts": [{"_id": "id", "status": "published", "content": "private"}]}
    assert p.report("demo", page=2)["posts"] == [{"id": "id", "scheduledFor": None, "status": "published"}]
    api.assert_called_once_with("/v1/posts?profileId=demo&page=2&limit=20")
    with pytest.raises(p.PostZenError):
        p.report("all", analytics=True)


def test_cognitive_proposal_only(api):
    api.return_value = {"posts": [{"content": "unsafe", "analytics": {"likes": 7}}],
                        "overview": {"totals": {"likes": 7, "views": "unsafe", "custom": 9}}, "truncated": False}
    llm = RecordingLLMAdapter(responder=lambda request: "Texto sugerido")
    loop = CognitiveLoop(CognitiveEngine(memory_store=InMemoryMemoryStore()), llm)
    body, _ = p.suggest(loop, "demo", "Anuncia el lanzamiento", ["linkedin:a"], [], when="now")
    assert json.loads(body)["content"] == "Texto sugerido"
    prompt = loop.history[0].content
    assert '"likes": 7' in prompt and "unsafe" not in prompt and "custom" not in prompt
    api.assert_called_once_with("/v1/analytics?profileId=demo&page=1&limit=20")


def test_cli_refuses_pipe(api, tmp_path, monkeypatch):
    file = tmp_path / "post.txt"
    file.write_text("Test", encoding="utf-8")
    monkeypatch.setattr(p.sys, "argv", ["cli", "--profile", "demo", "send", "--file", str(file),
                                       "--target", "linkedin:a", "--when", "now"])
    monkeypatch.setattr(p.sys, "stdin", Mock(isatty=lambda: False))
    with pytest.raises(SystemExit) as exc:
        p.main()
    assert exc.value.code == 1
    api.assert_not_called()


def test_expired_during_account_lookup(api):
    api.return_value = accounts()
    digest = p.plan(*ARGS, when=LATER)[1]
    with patch.object(p, "_check_time", side_effect=[None, p.PostZenError("expired")]):
        with pytest.raises(p.PostZenError, match="expired"):
            p.deliver(*ARGS, when=LATER, confirmation=digest)
    assert api.call_count == 1


def test_wrong_scheduled_time(api):
    api.side_effect = [accounts(), {"post": post("scheduled") | {"scheduledFor": "2099-01-02T11:00:00Z"}}]
    with pytest.raises(p.PostZenError):
        p.deliver(*ARGS, when=LATER, confirmation=p.plan(*ARGS, when=LATER)[1])
    assert api.call_count == 2
