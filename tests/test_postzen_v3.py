import json
from unittest.mock import Mock, patch

import pytest

from src.infinito3 import postzen as p

TARGETS = ["linkedin:a", "instagram:b"]
ROWS = [{"_id": account, "profileId": {"_id": "p"}, "platform": platform,
         "status": "connected", "isActive": True}
        for platform, account in [("linkedin", "a"), ("instagram", "b")]]


@pytest.fixture
def connection(monkeypatch):
    monkeypatch.setenv("POSTZEN_API_KEY", "fake-token")
    with patch.object(p.http.client, "HTTPSConnection") as factory:
        yield factory.return_value


def reply(data, status=200):
    response = Mock(status=status)
    response.read.return_value = json.dumps(data).encode()
    return response


@pytest.mark.parametrize("field", ["post", "existingPost"])
def test_save_only_draft(connection, field):
    connection.getresponse.side_effect = [
        reply({"accounts": ROWS}), reply({field: {"_id": "d", "status": "draft"}}, 201 if field == "post" else 200)]
    body, digest = p.preview("p", TARGETS, "Hola")
    connection.request.assert_not_called()
    assert p.save_draft("p", TARGETS[::-1], "Hola", digest) == "d"
    read, write = connection.request.call_args_list
    assert read.args == ("GET", "/v1/accounts?profileId=p&status=connected")
    assert write.args == ("POST", "/v1/posts")
    assert write.kwargs["headers"] == {"Authorization": "Bearer fake-token", "Content-Type": "application/json",
                                       "x-request-id": digest}
    assert write.kwargs["body"] == body
    assert json.loads(body) == {"content": "Hola", "isDraft": True, "platforms": [
        {"platform": "instagram", "accountId": "b"}, {"platform": "linkedin", "accountId": "a"}]}


@pytest.mark.parametrize("text", [" ", "sk-" + "a" * 24, "pzn_live_" + "b" * 64, "PIN: 1234"])
def test_block_unsafe(connection, text):
    with pytest.raises(p.PostZenError):
        p.preview("p", TARGETS, text)
    connection.request.assert_not_called()


def test_preview_bound_to_profile_targets_and_text(connection):
    _, digest = p.preview("p", TARGETS, "Hola")
    for args in [("p", TARGETS, "Otro"), ("q", TARGETS, "Hola"), ("p", TARGETS[:1], "Hola"),
                 ("p", ["x:a"], "Hola"), ("p", TARGETS * 2, "Hola")]:
        with pytest.raises(p.PostZenError):
            p.save_draft(*args, digest)
    connection.request.assert_not_called()


@pytest.mark.parametrize("change", [{"profileId": "other"}, {"status": "disconnected"},
                                    {"platform": "instagram"}, {"isActive": False}])
def test_invalid_target_blocks_entire_write(connection, change):
    connection.getresponse.return_value = reply({"accounts": [ROWS[0] | change, ROWS[1]]})
    with pytest.raises(p.PostZenError):
        p.save_draft("p", TARGETS, "Hola", p.preview("p", TARGETS, "Hola")[1])
    assert connection.request.call_count == 1


@pytest.mark.parametrize("result", [TimeoutError("fake-token"), reply({"error": "fake-token"}, 429),
                                    reply({"existingPost": {"_id": "d", "status": "published"}}),
                                    reply({"post": {"_id": "d", "status": "draft", "scheduledFor": "later"}})])
def test_no_retry_or_error_leak(connection, result):
    connection.getresponse.side_effect = [reply({"accounts": ROWS}), result]
    with pytest.raises(p.PostZenError) as error:
        p.save_draft("p", TARGETS, "Hola", p.preview("p", TARGETS, "Hola")[1])
    assert "fake-token" not in str(error.value)
    assert connection.request.call_count == 2


def test_no_key(connection, monkeypatch):
    monkeypatch.delenv("POSTZEN_API_KEY")
    with pytest.raises(p.PostZenError):
        p.accounts("p")
    connection.request.assert_not_called()
