"""Optional APNs wake-up; no photo, day, account or request ID leaves INFINITO.

Tokens live in RAM and are registered again when the user opens the app. No push if configuration is absent.
A push is only a hint to poll the authenticated endpoint, never authority to access the library.

`python -m infinito3.remote_photo_push` asks Apple whether the configured key is accepted, without any iPhone.
"""
import base64
import json
import os
import re
import sys
import threading
import time

_lock = threading.Lock()
_tokens = {}
_provider = None  # (configuration, when it was signed, the signed token)
MAX_TOKENS = 512
TOKEN_TTL = 7 * 86400
# Apple refuses a provider token older than an hour, and one signed again within 20 minutes of the last.
PROVIDER_TTL = 40 * 60
TOPIC = "com.infinitomemory.app"


def register(account, device, token):
    if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9]{32,512}", token) or len(token) % 2:
        raise ValueError("invalid_push_token")
    with _lock:
        now = time.monotonic()
        for key, (_, expires) in list(_tokens.items()):
            if expires <= now:
                _tokens.pop(key, None)
        key = (account, device)
        if key not in _tokens and len(_tokens) >= MAX_TOKENS:
            raise ValueError("push_capacity")
        _tokens[key] = (token, now + TOKEN_TTL)


def unregister(account, device):
    with _lock:
        _tokens.pop((account, device), None)


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _provider_token(team, kid, path):
    """The ES256 token that names this server to Apple, signed once and reused for PROVIDER_TTL."""
    global _provider
    with _lock:
        now = time.monotonic()
        if _provider and _provider[0] == (team, kid, path) and now - _provider[1] < PROVIDER_TTL:
            return _provider[2]
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec, utils
        with open(path, "rb") as f:
            key = serialization.load_pem_private_key(f.read(), password=None)
        unsigned = ".".join((_b64(json.dumps({"alg": "ES256", "kid": kid}).encode()),
                             _b64(json.dumps({"iss": team, "iat": int(time.time())}).encode())))
        r, s = utils.decode_dss_signature(key.sign(unsigned.encode(), ec.ECDSA(hashes.SHA256())))
        signed = unsigned + "." + _b64(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        _provider = ((team, kid, path), now, signed)
        return signed


def _post(token):
    """Apple's answer as (status, reason), or None when APNs is not configured."""
    team = os.getenv("INFINITO_APNS_TEAM_ID")
    kid = os.getenv("INFINITO_APNS_KEY_ID")
    path = os.getenv("INFINITO_APNS_KEY_FILE")
    if not (team and kid and path):
        return None
    # Imported only when configured. The key stays in the server's protected configuration.
    import httpx
    signed = _provider_token(team, kid, path)
    host = "api.sandbox.push.apple.com" if os.getenv("INFINITO_APNS_SANDBOX") == "1" else "api.push.apple.com"
    with httpx.Client(http2=True, timeout=5.0, trust_env=False) as client:
        response = client.post("https://" + host + "/3/device/" + token,
                               headers={"authorization": "bearer " + signed, "apns-topic": TOPIC,
                                        "apns-push-type": "background", "apns-priority": "5",
                                        "apns-expiration": str(int(time.time()) + 900),
                                        "apns-collapse-id": "infinito-photo-requests"},
                               json={"aps": {"content-available": 1}, "infinito_photo_requests": 1})
    if response.status_code == 200:
        return 200, ""
    try:
        reason = str(response.json().get("reason", ""))
    except (ValueError, AttributeError):
        reason = ""
    return response.status_code, reason if re.fullmatch(r"[A-Za-z]{1,64}", reason) else ""


def _deliver(account, targets):
    for device, token in targets:
        try:
            answer = _post(token)
        except Exception as exc:
            # Only the kind of failure: an HTTP error's message carries the address, and that carries the token.
            print(f"apns: not sent ({type(exc).__name__})", flush=True)
            continue
        if answer is None:
            print("apns: not sent (incomplete configuration)", flush=True)
            return
        status, reason = answer
        if status == 200:
            continue
        print(f"apns: refused {status} {reason}".rstrip(), flush=True)
        if status == 410:  # Unregistered: the app is gone from that phone.
            with _lock:
                if _tokens.get((account, device), ("", 0))[0] == token:
                    _tokens.pop((account, device))


def wake(account):
    """The foreground poll remains the fallback; neither tokens nor credentials are ever logged."""
    if not os.getenv("INFINITO_APNS_KEY_FILE"):
        return
    with _lock:
        now = time.monotonic()
        targets = [(device, token) for (owner, device), (token, expires) in _tokens.items()
                   if owner == account and expires > now][:4]
    if targets:
        threading.Thread(target=_deliver, args=(account, targets), daemon=True).start()


def check(out=print):
    """Ask Apple with a made-up device token: BadDeviceToken means it accepted the key, Key ID and Team ID."""
    try:
        answer = _post("0" * 64)
    except Exception as exc:
        out(f"APNs: no se pudo preguntar a Apple ({type(exc).__name__}).")
        return 1
    if answer is None:
        out("APNs: faltan INFINITO_APNS_TEAM_ID, INFINITO_APNS_KEY_ID o INFINITO_APNS_KEY_FILE.")
        return 1
    if answer == (400, "BadDeviceToken"):
        out("APNs: Apple acepta la clave, el Key ID y el Team ID. Falta probar el aviso en un iPhone.")
        return 0
    out(f"APNs: Apple lo rechaza: {answer[0]} {answer[1]}".rstrip())
    return 1


if __name__ == "__main__":
    sys.exit(check())
