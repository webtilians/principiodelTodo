"""A fake OpenClaw Gateway for the bridge's tests: WebSocket protocol v4 and POST /tools/invoke on one loopback port.

It speaks only what the documentation of v2026.12.12 states (docs/INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md §4): the
connect.challenge event, the connect request with client.id/mode, hello-ok, req/res frames with ok/payload/error, and
the HTTP invoke statuses. It never runs a tool: each answer is what the test configured.
"""
import base64
import hashlib
import json
import socket
import struct
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
CLIENT_IDS = {"webchat-ui", "openclaw-control-ui", "openclaw-browser-copilot", "openclaw-tui", "webchat", "cli",
              "gateway-client", "openclaw-macos", "openclaw-linux", "openclaw-ios", "openclaw-watchos",
              "openclaw-android", "node-host", "openclaw-worker", "test", "fingerprint", "openclaw-probe"}
CLIENT_MODES = {"webchat", "cli", "ui", "backend", "node", "worker", "probe", "test"}


def frame(opcode: int, payload: bytes, final: bool = True, masked: bool = False) -> bytes:
    head = bytes([(0x80 if final else 0) | opcode])
    length = len(payload)
    flag = 0x80 if masked else 0
    if length < 126:
        head += bytes([flag | length])
    elif length < 1 << 16:
        head += bytes([flag | 126]) + struct.pack("!H", length)
    else:
        head += bytes([flag | 127]) + struct.pack("!Q", length)
    if masked:
        key = b"\x01\x02\x03\x04"
        payload = bytes(byte ^ key[i % 4] for i, byte in enumerate(payload))
        return head + key + payload
    return head + payload


class Connection:
    def __init__(self, sock: socket.socket, leftover: bytes = b""):
        self.sock, self.buffer = sock, leftover

    def read_exact(self, count: int) -> bytes:
        while len(self.buffer) < count:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self.buffer += chunk
        data, self.buffer = self.buffer[:count], self.buffer[count:]
        return data

    def read_message(self) -> Tuple[int, bytes]:
        first, second = self.read_exact(2)
        opcode = first & 0x0F
        assert second & 0x80, "a client must mask its frames"
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self.read_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self.read_exact(8))[0]
        key = self.read_exact(4)
        data = self.read_exact(length)
        return opcode, bytes(byte ^ key[i % 4] for i, byte in enumerate(data))

    def send(self, data: bytes) -> None:
        self.sock.sendall(data)

    def send_json(self, value: Any) -> None:
        self.send(frame(0x1, json.dumps(value).encode("utf-8")))


class FakeGateway:
    """Start with .start(); .port is the loopback port. Configure before the client connects."""

    def __init__(self, token: str = "secret-token", version: str = "2026.12.12", protocol: int = 4):
        self.token, self.version, self.protocol = token, version, protocol
        self.challenge = True
        self.methods: Dict[str, Any] = {"health": {"ok": True, "uptimeMs": 1}}
        self.errors: Dict[str, dict] = {}
        self.invoke: Callable[[dict], Tuple[int, Any, Dict[str, str]]] = \
            lambda body: (200, {"ok": True, "result": {"echo": body.get("tool")}}, {})
        self.requests: List[dict] = []
        self.invocations: List[dict] = []
        self.http_headers: List[Dict[str, str]] = []
        self.connects: List[dict] = []
        self.before_answer: Optional[Callable[[Connection, dict], None]] = None
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(8)
        self.port = self.server.getsockname()[1]
        self.url = f"ws://127.0.0.1:{self.port}"
        self.stopped = False

    def start(self) -> "FakeGateway":
        threading.Thread(target=self._serve, daemon=True).start()
        return self

    def stop(self) -> None:
        self.stopped = True
        try:
            self.server.close()
        except OSError:
            pass

    def __enter__(self) -> "FakeGateway":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()

    def _serve(self) -> None:
        while not self.stopped:
            try:
                sock, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(sock,), daemon=True).start()

    def _handle(self, sock: socket.socket) -> None:
        sock.settimeout(10)
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = sock.recv(65536)
                if not chunk:
                    return
                data += chunk
            head, rest = data.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            headers = {}
            for line in lines[1:]:
                name, _, value = line.partition(":")
                headers[name.strip().lower()] = value.strip()
            if headers.get("upgrade", "").lower() == "websocket":
                self._websocket(sock, headers, rest)
            else:
                self._http(sock, lines[0], headers, rest)
        except (ConnectionError, OSError, AssertionError):
            pass
        finally:
            try:
                sock.close()
            except OSError:
                pass

    # HTTP /tools/invoke

    def _http(self, sock: socket.socket, request_line: str, headers: Dict[str, str], rest: bytes) -> None:
        method, path, _ = request_line.split(" ", 2)
        length = int(headers.get("content-length", "0"))
        while len(rest) < length:
            rest += sock.recv(65536)
        self.http_headers.append(headers)
        if method != "POST" or path != "/tools/invoke":
            return self._reply(sock, 404, {"ok": False, "error": {"type": "not_found", "message": "no route"}}, {})
        if headers.get("authorization") != f"Bearer {self.token}":
            return self._reply(sock, 401, {"ok": False, "error": {"type": "unauthorized", "message": "bad token"}}, {})
        body = json.loads(rest[:length].decode("utf-8"))
        self.invocations.append(body)
        status, answer, extra = self.invoke(body)
        if status is None:  # drop the connection without an answer
            return
        self._reply(sock, status, answer, extra)

    @staticmethod
    def _reply(sock: socket.socket, status: int, answer: Any, extra: Dict[str, str]) -> None:
        data = answer if isinstance(answer, bytes) else json.dumps(answer).encode("utf-8")
        head = [f"HTTP/1.1 {status} X", "Content-Type: application/json", f"Content-Length: {len(data)}",
                "Connection: close"] + [f"{name}: {value}" for name, value in extra.items()]
        sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + data)

    # WebSocket protocol v4

    def _websocket(self, sock: socket.socket, headers: Dict[str, str], rest: bytes) -> None:
        key = headers["sec-websocket-key"]
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        sock.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode("latin-1"))
        conn = Connection(sock, rest)
        if self.challenge:
            conn.send_json({"type": "event", "event": "connect.challenge", "payload": {"nonce": "n-1", "ts": 1}})
        opcode, data = conn.read_message()
        first = json.loads(data)
        if first.get("method") != "connect":
            conn.send(frame(0x8, struct.pack("!H", 1008) + b"connect first"))
            return
        params = first.get("params", {})
        self.connects.append(params)
        client = params.get("client", {})
        problem = None
        if client.get("id") not in CLIENT_IDS or client.get("mode") not in CLIENT_MODES:
            problem = ("INVALID_REQUEST", "client.id or client.mode not allowed")
        elif not client.get("version") or not client.get("platform"):
            problem = ("INVALID_REQUEST", "client.version and client.platform are required")
        elif not (params.get("minProtocol", 0) <= self.protocol <= params.get("maxProtocol", 0)):
            problem = ("PROTOCOL_MISMATCH", "unsupported protocol")
        elif params.get("auth", {}).get("token") != self.token:
            problem = ("UNAUTHORIZED", "bad token")
        if problem:
            conn.send_json({"type": "res", "id": first["id"], "ok": False,
                            "error": {"code": problem[0], "message": problem[1]}})
            conn.send(frame(0x8, struct.pack("!H", 1008)))
            return
        conn.send_json({"type": "res", "id": first["id"], "ok": True, "payload": {
            "type": "hello-ok", "protocol": self.protocol, "server": {"version": self.version, "connId": "c-1"},
            "features": {"methods": sorted(self.methods), "events": ["tick", "health"]},
            "snapshot": {}, "auth": {"role": "operator", "scopes": params.get("scopes", [])},
            "policy": {"maxPayload": 26214400, "maxBufferedBytes": 52428800, "tickIntervalMs": 15000}}})
        while True:
            opcode, data = conn.read_message()
            if opcode == 0x8:
                conn.send(frame(0x8, data[:2]))
                return
            if opcode != 0x1:
                continue
            request = json.loads(data)
            self.requests.append(request)
            if self.before_answer:
                self.before_answer(conn, request)
            method = request.get("method")
            if method in self.errors:
                conn.send_json({"type": "res", "id": request["id"], "ok": False, "error": self.errors[method]})
            elif method in self.methods:
                conn.send_json({"type": "res", "id": request["id"], "ok": True, "payload": self.methods[method]})
            else:
                conn.send_json({"type": "res", "id": request["id"], "ok": False,
                                "error": {"code": "INVALID_REQUEST", "message": f"unknown method {method}"}})
