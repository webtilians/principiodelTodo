"""The APNs wake-up, with Apple replaced by a stand-in: nothing here leaves the computer."""
import base64
import json
import sys
import types

import pytest

from src.infinito3 import remote_photo_push as push

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, utils  # noqa: E402

TOKEN = "ab" * 32


class Apple:
    def __init__(self):
        self.sent = []
        self.status, self.reason = 200, None
        self.fails = None

    def module(self):
        apple = self

        class Client:
            def __init__(self, **_):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def post(self, url, headers, json):
                if apple.fails:
                    raise apple.fails(url)
                apple.sent.append((url, headers, json))
                return types.SimpleNamespace(status_code=apple.status, json=lambda: {"reason": apple.reason})

        return types.SimpleNamespace(Client=Client)


@pytest.fixture
def apple(monkeypatch, tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "AuthKey_TEST.p8"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    monkeypatch.setenv("INFINITO_APNS_TEAM_ID", "TEAM123456")
    monkeypatch.setenv("INFINITO_APNS_KEY_ID", "KEY1234567")
    monkeypatch.setenv("INFINITO_APNS_KEY_FILE", str(path))
    monkeypatch.delenv("INFINITO_APNS_SANDBOX", raising=False)
    monkeypatch.setattr(push, "_provider", None)
    monkeypatch.setattr(push, "_tokens", {})
    fake = Apple()
    fake.key = key.public_key()
    monkeypatch.setitem(sys.modules, "httpx", fake.module())
    return fake


def part(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def test_provider_token_is_signed_once_and_renewed_before_an_hour(apple, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(push.time, "monotonic", lambda: now[0])
    push.register("ana", "phone", TOKEN)
    push._deliver("ana", [("phone", TOKEN)])
    now[0] += push.PROVIDER_TTL - 1
    push._deliver("ana", [("phone", TOKEN)])
    now[0] += 1
    push._deliver("ana", [("phone", TOKEN)])
    signed = [headers["authorization"].split()[1] for _, headers, _ in apple.sent]
    assert signed[0] == signed[1] != signed[2]
    assert 20 * 60 <= push.PROVIDER_TTL < 60 * 60

    head, claims, signature = signed[0].split(".")
    assert json.loads(part(head)) == {"alg": "ES256", "kid": "KEY1234567"}
    assert json.loads(part(claims))["iss"] == "TEAM123456"
    raw = part(signature)
    apple.key.verify(utils.encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")),
                     (head + "." + claims).encode(), ec.ECDSA(hashes.SHA256()))

    url, headers, body = apple.sent[0]
    assert url == "https://api.push.apple.com/3/device/" + TOKEN
    assert headers["apns-push-type"] == "background" and headers["apns-topic"] == push.TOPIC
    assert body == {"aps": {"content-available": 1}, "infinito_photo_requests": 1}


def test_refusals_are_logged_without_the_token_and_a_gone_phone_is_forgotten(apple, capsys):
    push.register("ana", "phone", TOKEN)
    apple.status, apple.reason = 403, "InvalidProviderToken"
    push._deliver("ana", [("phone", TOKEN)])
    assert ("ana", "phone") in push._tokens
    apple.status, apple.reason = 410, "Unregistered"
    push._deliver("ana", [("phone", TOKEN)])
    assert push._tokens == {}
    apple.fails = RuntimeError  # its message is the address, token included, as with a real HTTP error
    push._deliver("ana", [("phone", TOKEN)])
    out = capsys.readouterr().out
    assert out.splitlines() == ["apns: refused 403 InvalidProviderToken", "apns: refused 410 Unregistered",
                                "apns: not sent (RuntimeError)"]
    assert TOKEN not in out


@pytest.mark.parametrize("status, reason, code", [(400, "BadDeviceToken", 0), (403, "InvalidProviderToken", 1),
                                                  (200, None, 1)])
def test_check_tells_whether_apple_accepts_the_key(apple, status, reason, code):
    apple.status, apple.reason = status, reason
    said = []
    assert push.check(said.append) == code
    assert said and "0" * 64 not in said[0]


def test_check_without_a_configuration_or_a_key_file(apple, monkeypatch):
    said = []
    monkeypatch.setenv("INFINITO_APNS_KEY_FILE", "no-such-file.p8")
    assert push.check(said.append) == 1
    monkeypatch.delenv("INFINITO_APNS_KEY_ID")
    assert push.check(said.append) == 1
    assert "FileNotFoundError" in said[0] and "INFINITO_APNS_KEY_ID" in said[1]
    assert apple.sent == []
