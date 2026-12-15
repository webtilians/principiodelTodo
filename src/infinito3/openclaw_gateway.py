"""OC-01: a thin client of an OpenClaw Gateway, the external capability provider INFINITO reuses.

OpenClaw (https://github.com/openclaw/openclaw, MIT) is a self-hosted gateway of channels, tools, plugins, agents and
nodes. INFINITO does not fork or embed it: the official gateway runs as its own service, at a pinned stable version,
and this module talks to it through the two documented surfaces (docs/INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md):

- the WebSocket protocol (v4) for discovery: tools.catalog, tools.effective, plugins.list, channels.status,
  models.list, node.list, skills.status, commands.list and health;
- the HTTP endpoint POST /tools/invoke for running one tool, subject to the gateway's own policy.

No model is asked to choose anything here: the bridge names the tool and its arguments.

What this client refuses on its own, whatever the gateway would allow:
- a gateway that is not on this machine (loopback), unless the owner says so and the connection is wss:// (TLS):
  OpenClaw's own guidance is to keep the gateway on loopback, a tailnet or private ingress;
- running a tool when the gateway's version is not the pinned one: the catalog of another version is not the one
  that was reviewed, so it is still listed, never run;
- assuming success from HTTP 200: only a JSON body whose ok is true is a success, and anything ambiguous after the
  request left (a timeout, a dropped connection, a 502 or 504, a body that is not JSON) is "unknown", which the
  dispatcher must never retry blindly for a tool with external effects.

The gateway's token or password is read from the environment when a connection opens and is never stored, logged or
put in a snapshot. Note OpenClaw's own warning: a shared-secret caller is admitted as the gateway's owner, whatever
narrower scopes it declares, so the scopes asked for here are a statement of intent, not a boundary; INFINITO's
boundary is its own dispatcher policy (openclaw_dispatch.py in OC-03) and the gateway's tool policy.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

from .openclaw_ws import ConnectionClosed, WebSocket, WebSocketError, split_url

# The version reviewed in the OC-00 ADR. Changing it is a reviewed change: a new catalog snapshot and a diff.
PINNED_VERSION = "2026.12.12"
PROTOCOL_VERSION = 4
DEFAULT_URL = "ws://127.0.0.1:18789"
TOKEN_ENV = "OPENCLAW_GATEWAY_TOKEN"
PASSWORD_ENV = "OPENCLAW_GATEWAY_PASSWORD"
# The session whose tools.effective preview the bridge reads. There is no default: 2026.12.12 refuses "main"
# ("unknown session key") until a session exists, and its keys look like agent:<agent>:<kind>:<uuid>.
SESSION_ENV = "INFINITO_OPENCLAW_SESSION"
# A trusted local backend may omit a device identity on direct loopback with the shared token (handshake docs).
CLIENT_ID = "gateway-client"
CLIENT_MODE = "backend"
CLIENT_VERSION = "infinito-openclaw-bridge/1"
READ_SCOPES = ("operator.read",)
WRITE_SCOPES = ("operator.read", "operator.write")
CHALLENGE_WAIT = 2.0
MAX_EVENTS_KEPT = 200
MAX_INVOKE_BODY = 2 * 1024 * 1024  # the gateway's default body limit for /tools/invoke
MAX_INVOKE_ANSWER = 8 * 1024 * 1024

# The outcomes of one invocation. Only "succeeded" says the gateway reported the tool returned; "refused" and
# "not_run" say it did not run; "failed" says it ran and reported an error; "unknown" says nobody can tell.
OUTCOMES = ("succeeded", "refused", "not_run", "failed", "unknown")


class GatewayError(Exception):
    """The gateway answered a request with an error (its code, message, details and whether to retry)."""

    def __init__(self, code: str, message: str = "", details: Optional[dict] = None, retryable: bool = False):
        super().__init__(f"{code}: {message}" if message else code)
        self.code, self.message, self.details, self.retryable = code, message, details or {}, retryable


class BridgeRefused(Exception):
    """The bridge itself refused (a remote gateway without permission, a missing secret, a version mismatch...)."""


def _normalize_version(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    return text[1:] if text[:1] in ("v", "V") else text


def is_loopback(host: str) -> bool:
    if host.lower() in ("localhost", "localhost."):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@dataclass
class GatewayConfig:
    """Where the gateway is and how to reach it. No secret lives here: only the names of the variables that hold
    them, read when a connection opens."""

    url: str = DEFAULT_URL
    pinned_version: str = PINNED_VERSION
    token_env: str = TOKEN_ENV
    password_env: str = PASSWORD_ENV
    allow_remote: bool = False
    timeout: float = 30.0
    client_id: str = CLIENT_ID
    client_mode: str = CLIENT_MODE
    agent_id: Optional[str] = None

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> "GatewayConfig":
        env = os.environ if environ is None else environ
        config = cls()
        config.url = env.get("INFINITO_OPENCLAW_URL", config.url).strip() or config.url
        config.pinned_version = env.get("INFINITO_OPENCLAW_VERSION", config.pinned_version).strip() or PINNED_VERSION
        config.allow_remote = env.get("INFINITO_OPENCLAW_ALLOW_REMOTE", "").strip().lower() in ("1", "yes", "on")
        agent = env.get("INFINITO_OPENCLAW_AGENT", "").strip()
        config.agent_id = agent or None
        return config

    def check(self) -> Tuple[str, str, int]:
        """(scheme, host, port) once the URL is one the bridge may use."""
        try:
            scheme, host, port, _ = split_url(self.url)
        except WebSocketError as error:
            raise BridgeRefused(str(error)) from None
        if not is_loopback(host):
            if not self.allow_remote:
                raise BridgeRefused("the gateway must be on this machine (loopback); a remote gateway needs "
                                    "INFINITO_OPENCLAW_ALLOW_REMOTE=on and a wss:// URL")
            if scheme != "wss":
                raise BridgeRefused("a remote gateway is reached only over wss:// (TLS)")
        return scheme, host, port

    def http_base(self) -> str:
        scheme, host, port = self.check()
        parts = urlsplit(self.url)
        netloc = parts.netloc.rsplit("@", 1)[-1]
        return urlunsplit(("https" if scheme == "wss" else "http", netloc, "", "", ""))

    def secret(self, environ: Optional[Dict[str, str]] = None) -> Tuple[str, str]:
        """("token" or "password", value) from the environment."""
        env = os.environ if environ is None else environ
        token = env.get(self.token_env, "")
        if token:
            return "token", token
        password = env.get(self.password_env, "")
        if password:
            return "password", password
        raise BridgeRefused(f"no gateway secret: set {self.token_env} (or {self.password_env}) for the bridge")


@dataclass
class Hello:
    """What the gateway said when the connection opened, without anything sensitive."""

    protocol: int
    server_version: Optional[str]
    pinned_version: str
    methods: List[str] = field(default_factory=list)
    events: List[str] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    role: Optional[str] = None
    scopes: List[str] = field(default_factory=list)
    max_payload: Optional[int] = None

    @property
    def version_matches(self) -> bool:
        return _normalize_version(self.server_version) == _normalize_version(self.pinned_version)

    def summary(self) -> dict:
        return {"protocol": self.protocol, "server_version": self.server_version,
                "pinned_version": self.pinned_version, "version_matches": self.version_matches,
                "role": self.role, "scopes": sorted(self.scopes), "advertised_methods": len(self.methods),
                "capabilities": sorted(self.capabilities)}


def _strings(value: Any) -> List[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def read_hello(payload: Any, pinned_version: str) -> Hello:
    if not isinstance(payload, dict) or payload.get("type") != "hello-ok":
        raise GatewayError("BAD_HELLO", "the gateway's first answer was not hello-ok")
    protocol = payload.get("protocol")
    if protocol != PROTOCOL_VERSION:
        raise GatewayError("PROTOCOL_MISMATCH", f"the gateway speaks protocol {protocol}, the bridge {PROTOCOL_VERSION}")
    server = payload.get("server") if isinstance(payload.get("server"), dict) else {}
    features = payload.get("features") if isinstance(payload.get("features"), dict) else {}
    auth = payload.get("auth") if isinstance(payload.get("auth"), dict) else {}
    policy = payload.get("policy") if isinstance(payload.get("policy"), dict) else {}
    capabilities = features.get("capabilities")
    if isinstance(capabilities, dict):
        capabilities = [name for name, on in capabilities.items() if on]
    max_payload = policy.get("maxPayload")
    return Hello(protocol=protocol, server_version=server.get("version") if isinstance(server.get("version"), str)
                 else None, pinned_version=pinned_version, methods=_strings(features.get("methods")),
                 events=_strings(features.get("events")), capabilities=_strings(capabilities),
                 role=auth.get("role") if isinstance(auth.get("role"), str) else None,
                 scopes=_strings(auth.get("scopes")),
                 max_payload=max_payload if isinstance(max_payload, int) and max_payload > 0 else None)


class GatewayClient:
    """One WebSocket connection to the gateway, for requests and their answers. Use as a context manager."""

    def __init__(self, config: GatewayConfig, *, scopes: Sequence[str] = READ_SCOPES,
                 environ: Optional[Dict[str, str]] = None,
                 connector: Optional[Callable[..., WebSocket]] = None):
        self.config = config
        self.scopes = list(scopes)
        self.environ = environ
        self.connector = connector or WebSocket.connect
        self.ws: Optional[WebSocket] = None
        self.hello: Optional[Hello] = None
        self.challenge: Optional[dict] = None
        self.events: List[dict] = []

    def __enter__(self) -> "GatewayClient":
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def open(self) -> Hello:
        self.config.check()
        kind, value = self.config.secret(self.environ)
        try:
            self.ws = self.connector(self.config.url, timeout=self.config.timeout)
        except (WebSocketError, OSError) as error:
            raise GatewayError("UNREACHABLE", str(error), retryable=True) from None
        try:
            self._await_challenge()
            params = {
                "minProtocol": PROTOCOL_VERSION, "maxProtocol": PROTOCOL_VERSION,
                "client": {"id": self.config.client_id, "version": CLIENT_VERSION,
                           "platform": _platform(), "mode": self.config.client_mode,
                           "displayName": "INFINITO bridge"},
                "role": "operator", "scopes": self.scopes, "caps": [], "commands": [], "permissions": {},
                "auth": {kind: value}, "locale": "es-ES", "userAgent": CLIENT_VERSION,
            }
            payload = self._request("connect", params)
            self.hello = read_hello(payload, self.config.pinned_version)
            if self.hello.max_payload:
                self.ws.max_message = min(self.ws.max_message, self.hello.max_payload)
            return self.hello
        except BaseException:
            self.close()
            raise

    def _await_challenge(self) -> None:
        """The gateway may send connect.challenge first; a backend on loopback does not sign it, but reads it."""
        assert self.ws is not None
        self.ws.settimeout(CHALLENGE_WAIT)
        try:
            frame = self._frame()
        except socket.timeout:
            frame = None
        finally:
            self.ws.settimeout(self.config.timeout)
        if frame is None:
            return
        if frame.get("type") == "event" and frame.get("event") == "connect.challenge":
            self.challenge = frame.get("payload") if isinstance(frame.get("payload"), dict) else {}
        else:
            self._keep_event(frame)

    def _frame(self) -> dict:
        assert self.ws is not None
        text = self.ws.recv()
        try:
            frame = json.loads(text)
        except ValueError:
            raise GatewayError("BAD_FRAME", "the gateway sent a frame that is not JSON") from None
        if not isinstance(frame, dict):
            raise GatewayError("BAD_FRAME", "the gateway sent a frame that is not an object")
        return frame

    def _keep_event(self, frame: dict) -> None:
        if frame.get("type") == "event" and len(self.events) < MAX_EVENTS_KEPT:
            self.events.append({"event": frame.get("event"), "seq": frame.get("seq")})

    def _request(self, method: str, params: Optional[dict]) -> Any:
        if self.ws is None:
            raise BridgeRefused("the connection is not open")
        request_id = uuid.uuid4().hex
        frame = {"type": "req", "id": request_id, "method": method, "params": params or {}}
        try:
            self.ws.send_text(json.dumps(frame, separators=(",", ":")))
            deadline = time.monotonic() + self.config.timeout
            while True:
                if time.monotonic() > deadline:
                    raise GatewayError("TIMEOUT", f"no answer to {method} in {self.config.timeout:g} s", retryable=True)
                answer = self._frame()
                if answer.get("type") == "res" and answer.get("id") == request_id:
                    break
                self._keep_event(answer)
        except socket.timeout:
            raise GatewayError("TIMEOUT", f"no answer to {method} in {self.config.timeout:g} s",
                               retryable=True) from None
        except ConnectionClosed as closed:
            raise GatewayError("CLOSED", f"the gateway closed the connection ({closed.code}) {closed.reason}",
                               retryable=True) from None
        except WebSocketError as error:
            raise GatewayError("PROTOCOL", str(error)) from None
        if answer.get("ok") is True:
            return answer.get("payload")
        error = answer.get("error") if isinstance(answer.get("error"), dict) else {}
        raise GatewayError(str(error.get("code") or "ERROR"), str(error.get("message") or ""),
                           error.get("details") if isinstance(error.get("details"), dict) else None,
                           bool(error.get("retryable")))

    def call(self, method: str, params: Optional[dict] = None) -> Any:
        if self.hello is None:
            raise BridgeRefused("the connection is not open")
        return self._request(method, params)

    def close(self) -> None:
        if self.ws is not None:
            self.ws.close()
            self.ws = None


def _platform() -> str:
    import sys

    return {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


# Discovery: every documented read method, one at a time, each allowed to fail on its own.

DISCOVERY: Tuple[Tuple[str, str, Callable[[GatewayConfig, Optional[str]], Optional[dict]]], ...] = (
    ("health", "health", lambda config, session: {}),
    ("tools_catalog", "tools.catalog", lambda config, session: {"agentId": config.agent_id} if config.agent_id else {}),
    ("tools_effective", "tools.effective", lambda config, session: {"sessionKey": session} if session else None),
    ("plugins", "plugins.list", lambda config, session: {}),
    ("channels", "channels.status", lambda config, session: {}),
    ("models", "models.list", lambda config, session: {"view": "configured"}),
    ("nodes", "node.list", lambda config, session: {}),
    ("skills", "skills.status", lambda config, session: {"agentId": config.agent_id} if config.agent_id else {}),
    ("commands", "commands.list", lambda config, session: {"scope": "both"}),
)


def session_from_env(environ: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The session key the owner set in INFINITO_OPENCLAW_SESSION, or None."""
    value = (os.environ if environ is None else environ).get(SESSION_ENV, "").strip()
    return value or None


def list_sessions(client: GatewayClient) -> List[dict]:
    """The gateway's sessions (sessions.list, read-only): key, label, how and when, nothing else of them."""
    if client.hello is None:
        raise BridgeRefused("the connection is not open")
    payload = client.call("sessions.list", {})
    found = []
    for item in (payload.get("sessions") if isinstance(payload, dict) else None) or []:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            continue
        label = item.get("label") or (item.get("entry") or {}).get("label")
        found.append({"key": item["key"][:200], "label": label[:120] if isinstance(label, str) else None,
                      "created_via": item.get("createdVia") if isinstance(item.get("createdVia"), str) else None,
                      "updated_at": item.get("updatedAt") if isinstance(item.get("updatedAt"), (int, float)) else None})
    return found


def discover(client: GatewayClient, session_key: Optional[str] = None) -> Dict[str, Any]:
    """The raw answers of the discovery methods, and per method whether it answered: {"hello": ..., "sources": {name:
    {"method", "ok", "error"?}}, "raw": {name: payload}}. Nothing here asks a model or changes the gateway."""
    if client.hello is None:
        raise BridgeRefused("the connection is not open")
    sources: Dict[str, dict] = {}
    raw: Dict[str, Any] = {}
    for name, method, params_of in DISCOVERY:
        params = params_of(client.config, session_key)
        if params is None:
            sources[name] = {"method": method, "ok": False, "error": "skipped: no session key given"}
            continue
        try:
            raw[name] = client.call(method, params)
            sources[name] = {"method": method, "ok": True}
        except GatewayError as error:
            sources[name] = {"method": method, "ok": False, "error": error.code,
                             **({"missing_scope": error.details.get("missingScope")}
                                if error.details.get("missingScope") else {})}
            if error.code in ("CLOSED", "PROTOCOL"):
                break
    return {"hello": client.hello.summary(), "sources": sources, "raw": raw}


# Invocation over HTTP: one tool, by name, with its arguments.

@dataclass
class Invocation:
    outcome: str
    status: Optional[int]
    tool: str
    result: Any = None
    error: Optional[dict] = None
    requires_approval: bool = False
    retry_after: Optional[float] = None

    def to_dict(self) -> dict:
        data = {"outcome": self.outcome, "status": self.status, "tool": self.tool}
        if self.outcome == "succeeded":
            data["result"] = self.result
        if self.error:
            data["error"] = self.error
        if self.requires_approval:
            data["requires_approval"] = True
        if self.retry_after is not None:
            data["retry_after"] = self.retry_after
        return data


def outcome_of(status: Optional[int], body: Any) -> str:
    """What an answer of /tools/invoke means, by its documented statuses: never a success without ok true."""
    if status is None:
        return "unknown"
    if status == 200:
        return "succeeded" if isinstance(body, dict) and body.get("ok") is True else "unknown"
    if status in (400, 401, 403, 404, 405, 413):
        return "refused"
    if status in (408, 429, 503):
        return "not_run"
    if status == 500 and isinstance(body, dict) and body.get("ok") is False:
        return "failed"
    return "unknown"


def invoke_http(config: GatewayConfig, tool: str, args: Optional[dict] = None, *, session_key: Optional[str] = None,
                idempotency_key: Optional[str] = None, environ: Optional[Dict[str, str]] = None,
                opener: Optional[Callable[..., Any]] = None) -> Invocation:
    """POST /tools/invoke for one tool. The caller (the dispatcher) has already checked the bridge's policy; the
    gateway checks its own. A pinned-version check is the caller's too (it needs a hello)."""
    if not isinstance(tool, str) or not tool or len(tool) > 200:
        raise BridgeRefused("a tool name is 1 to 200 characters")
    base = config.http_base()
    kind, value = config.secret(environ)
    body: Dict[str, Any] = {"tool": tool, "args": args or {}}
    if session_key:
        body["sessionKey"] = session_key
    if config.agent_id and not session_key:
        body["agentId"] = config.agent_id
    if idempotency_key:
        body["idempotencyKey"] = idempotency_key
    data = json.dumps(body, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_INVOKE_BODY:
        raise BridgeRefused("the invocation is over the gateway's 2 MB limit")
    request = urllib.request.Request(base + "/tools/invoke", data=data, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {value}"})
    open_ = opener or urllib.request.urlopen
    status: Optional[int] = None
    answer: Any = None
    retry_after: Optional[float] = None
    try:
        with open_(request, timeout=config.timeout) as response:
            status = response.status
            answer = _json(response.read(MAX_INVOKE_ANSWER + 1))
    except urllib.error.HTTPError as error:
        status = error.code
        try:
            answer = _json(error.read(MAX_INVOKE_ANSWER + 1))
        except OSError:
            answer = None
        retry_after = _seconds(error.headers.get("Retry-After") if error.headers else None)
    except (urllib.error.URLError, socket.timeout, ConnectionError, OSError):
        # The request may have arrived and run: nobody can tell.
        return Invocation("unknown", None, tool, error={"type": "transport", "message": "no answer from the gateway"})
    outcome = outcome_of(status, answer)
    error_part = answer.get("error") if isinstance(answer, dict) and isinstance(answer.get("error"), dict) else None
    safe_error = None
    if error_part:
        safe_error = {name: error_part[name] for name in ("type", "message", "code") if name in error_part}
    elif outcome != "succeeded":
        safe_error = {"type": "http", "message": f"HTTP {status}"}
    return Invocation(outcome, status, tool, result=answer.get("result") if outcome == "succeeded" else None,
                      error=safe_error,
                      requires_approval=bool(error_part and error_part.get("requiresApproval")),
                      retry_after=retry_after)


def _json(data: bytes) -> Any:
    if len(data) > MAX_INVOKE_ANSWER:
        return None
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def _seconds(value: Optional[str]) -> Optional[float]:
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None
