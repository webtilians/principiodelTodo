"""Optional APNs wake-up; no photo, day, account or request ID leaves INFINITO.

Tokens live in RAM and are registered again when the user opens the app. No push if configuration is absent.
A push is only a hint to poll the authenticated endpoint, never authority to access the library.
"""
import base64
import json
import os
import re
import threading
import time

_lock = threading.Lock()
_tokens = {}
MAX_TOKENS = 512
TOKEN_TTL = 7 * 86400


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


def _send(token):
    team = os.getenv("INFINITO_APNS_TEAM_ID")
    kid = os.getenv("INFINITO_APNS_KEY_ID")
    path = os.getenv("INFINITO_APNS_KEY_FILE")
    if not (team and kid and path):
        return False
    # Imported only when configured. The key stays in the server's protected configuration.
    import httpx
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, utils
    with open(path, "rb") as f:
        key = serialization.load_pem_private_key(f.read(), password=None)
    unsigned = ".".join((_b64(json.dumps({"alg": "ES256", "kid": kid}).encode()),
                         _b64(json.dumps({"iss": team, "iat": int(time.time())}).encode())))
    r, s = utils.decode_dss_signature(key.sign(unsigned.encode(), ec.ECDSA(hashes.SHA256())))
    jwt = unsigned + "." + _b64(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    host = "api.sandbox.push.apple.com" if os.getenv("INFINITO_APNS_SANDBOX") == "1" else "api.push.apple.com"
    with httpx.Client(http2=True, timeout=5.0, trust_env=False) as client:
        response = client.post("https://" + host + "/3/device/" + token,
                               headers={"authorization": "bearer " + jwt, "apns-topic": "com.infinitomemory.app",
                                        "apns-push-type": "background", "apns-priority": "5",
                                        "apns-expiration": str(int(time.time()) + 900),
                                        "apns-collapse-id": "infinito-photo-requests"},
                               json={"aps": {"content-available": 1}, "infinito_photo_requests": 1})
        return response.status_code == 200


def wake(account):
    if not os.getenv("INFINITO_APNS_KEY_FILE"):
        return
    with _lock:
        now = time.monotonic()
        tokens = [token for (owner, _), (token, expires) in _tokens.items() if owner == account and expires > now][:4]
    def send():
        for token in tokens:
            try:
                _send(token)
            except Exception:
                # The foreground poll remains the fallback; never log tokens or credentials.
                pass
    if tokens:
        threading.Thread(target=send, daemon=True).start()
