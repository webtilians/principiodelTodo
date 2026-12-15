"""A minimal WebSocket client (RFC 6455), standard library only, for the OpenClaw Gateway bridge.

INFINITO's core uses only the standard library (AGENTS.md), and the bridge needs a small part of WebSocket: one
client connection that sends and receives JSON text frames, answers pings and closes cleanly. That is what this module
does and nothing more: no extensions, no compression, no subprotocols, no server side.

Build or reuse (docs/INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md): OpenClaw's own client is TypeScript and cannot be
imported from Python; the reusable Python libraries (websockets, websocket-client) would be the core's first runtime
dependency for about two hundred lines of framing. The official CLI (`openclaw gateway call <method> --params ...`) is
the reuse path when the bridge runs where OpenClaw is installed; this client is for the hosts where it is not.

Frames from the server must be unmasked and every frame this client sends is masked, as the RFC requires. A message
larger than max_message is refused before it is read whole, so a gateway (or anything pretending to be one) cannot make
the bridge hold more than that in memory.
"""
from __future__ import annotations

import base64
import hashlib
import os
import socket
import ssl
import struct
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
# OpenClaw's gateway accepts up to 25 MiB per frame after the handshake (hello-ok.policy.maxPayload).
MAX_MESSAGE = 25 * 1024 * 1024
MAX_HEADERS = 16 * 1024

OP_CONTINUATION, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA


class WebSocketError(Exception):
    """The connection could not be opened or broke the protocol."""


class ConnectionClosed(WebSocketError):
    """The other side closed the connection (code and reason as it sent them)."""

    def __init__(self, code: Optional[int], reason: str = ""):
        super().__init__(f"connection closed ({code}): {reason}" if code else "connection closed")
        self.code, self.reason = code, reason


def accept_key(key: str) -> str:
    """The Sec-WebSocket-Accept a server must answer for a Sec-WebSocket-Key."""
    return base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")


def split_url(url: str) -> Tuple[str, str, int, str]:
    """(scheme, host, port, path) of a ws:// or wss:// URL."""
    parts = urlsplit(url)
    if parts.scheme not in ("ws", "wss"):
        raise WebSocketError("a WebSocket URL starts with ws:// or wss://")
    if not parts.hostname:
        raise WebSocketError("the WebSocket URL has no host")
    port = parts.port or (443 if parts.scheme == "wss" else 80)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return parts.scheme, parts.hostname, port, path


def _mask(payload: bytes, key: bytes) -> bytes:
    if not payload:
        return payload
    repeated = (key * (len(payload) // 4 + 1))[:len(payload)]
    return (int.from_bytes(payload, "big") ^ int.from_bytes(repeated, "big")).to_bytes(len(payload), "big")


def encode_frame(opcode: int, payload: bytes, *, masked: bool = True) -> bytes:
    """One final frame. A client masks every frame it sends."""
    head = bytes([0x80 | opcode])
    length = len(payload)
    flag = 0x80 if masked else 0
    if length < 126:
        head += bytes([flag | length])
    elif length < 1 << 16:
        head += bytes([flag | 126]) + struct.pack("!H", length)
    else:
        head += bytes([flag | 127]) + struct.pack("!Q", length)
    if not masked:
        return head + payload
    key = os.urandom(4)
    return head + key + _mask(payload, key)


class WebSocket:
    """One open client connection. Not thread-safe: one caller at a time."""

    def __init__(self, sock: socket.socket, *, max_message: int = MAX_MESSAGE):
        self.sock = sock
        self.max_message = max_message
        self.closed = False
        self._buffer = b""

    # Opening.

    @classmethod
    def connect(cls, url: str, *, timeout: float = 10.0, headers: Optional[Dict[str, str]] = None,
                max_message: int = MAX_MESSAGE, ssl_context: Optional[ssl.SSLContext] = None) -> "WebSocket":
        scheme, host, port, path = split_url(url)
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as error:
            raise WebSocketError(f"cannot reach {host}:{port}: {error}") from None
        try:
            if scheme == "wss":
                sock = (ssl_context or ssl.create_default_context()).wrap_socket(sock, server_hostname=host)
            sock.settimeout(timeout)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            host_header = host if port in (80, 443) else f"{host}:{port}"
            if ":" in host and not host.startswith("["):
                host_header = f"[{host}]:{port}"
            lines = [f"GET {path} HTTP/1.1", f"Host: {host_header}", "Upgrade: websocket", "Connection: Upgrade",
                     f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"]
            for name, value in (headers or {}).items():
                if "\r" in name or "\n" in name or "\r" in value or "\n" in value:
                    raise WebSocketError("a header cannot hold a line break")
                lines.append(f"{name}: {value}")
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
            ws = cls(sock, max_message=max_message)
            status, answer = ws._read_handshake()
            if status != 101:
                raise WebSocketError(f"the server did not switch to WebSocket (HTTP {status})")
            if answer.get("sec-websocket-accept") != accept_key(key):
                raise WebSocketError("the server's Sec-WebSocket-Accept does not match")
            if answer.get("upgrade", "").lower() != "websocket":
                raise WebSocketError("the server did not upgrade to websocket")
            return ws
        except BaseException:
            sock.close()
            raise

    def _read_handshake(self) -> Tuple[int, Dict[str, str]]:
        while b"\r\n\r\n" not in self._buffer:
            if len(self._buffer) > MAX_HEADERS:
                raise WebSocketError("the handshake answer is too long")
            chunk = self._recv_some()
            self._buffer += chunk
        head, self._buffer = self._buffer.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        try:
            status = int(lines[0].split(" ", 2)[1])
        except (IndexError, ValueError):
            raise WebSocketError("the handshake answer is not HTTP") from None
        headers = {}
        for line in lines[1:]:
            name, _, value = line.partition(":")
            headers[name.strip().lower()] = value.strip()
        return status, headers

    # Reading.

    def _recv_some(self) -> bytes:
        try:
            chunk = self.sock.recv(65536)
        except socket.timeout:
            raise
        except OSError as error:
            self.closed = True
            raise ConnectionClosed(None, str(error)) from None
        if not chunk:
            self.closed = True
            raise ConnectionClosed(None, "the connection ended")
        return chunk

    def _read_exact(self, count: int) -> bytes:
        while len(self._buffer) < count:
            self._buffer += self._recv_some()
        data, self._buffer = self._buffer[:count], self._buffer[count:]
        return data

    def _read_frame(self) -> Tuple[bool, int, bytes]:
        first, second = self._read_exact(2)
        final, opcode = bool(first & 0x80), first & 0x0F
        if first & 0x70:
            raise WebSocketError("the server used an extension this client did not ask for")
        if second & 0x80:
            raise WebSocketError("a server must not mask its frames")
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._read_exact(8))[0]
        if opcode >= 0x8 and (length > 125 or not final):
            raise WebSocketError("a control frame is at most 125 bytes and never fragmented")
        if length > self.max_message:
            raise WebSocketError(f"a frame of {length} bytes is over the limit of {self.max_message}")
        return final, opcode, self._read_exact(length)

    def recv(self) -> str:
        """The next text message. Pings are answered and pongs skipped on the way; a close raises ConnectionClosed.
        socket.timeout passes through: the connection stays usable."""
        if self.closed:
            raise ConnectionClosed(None, "already closed")
        parts, kind, size = [], None, 0
        while True:
            final, opcode, payload = self._read_frame()
            if opcode == OP_PING:
                self._send(OP_PONG, payload)
                continue
            if opcode == OP_PONG:
                continue
            if opcode == OP_CLOSE:
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else None
                reason = payload[2:].decode("utf-8", "replace")
                try:
                    self._send(OP_CLOSE, payload[:2])
                except (OSError, WebSocketError):
                    pass
                self._shutdown()
                raise ConnectionClosed(code, reason)
            if opcode == OP_CONTINUATION:
                if kind is None:
                    raise WebSocketError("a continuation frame with nothing to continue")
            elif opcode in (OP_TEXT, OP_BINARY):
                if kind is not None:
                    raise WebSocketError("a new message began before the last one ended")
                kind = opcode
            else:
                raise WebSocketError(f"unknown opcode {opcode}")
            size += len(payload)
            if size > self.max_message:
                raise WebSocketError(f"a message over the limit of {self.max_message} bytes")
            parts.append(payload)
            if final:
                break
        if kind != OP_TEXT:
            raise WebSocketError("the gateway speaks JSON text frames; a binary message came")
        try:
            return b"".join(parts).decode("utf-8")
        except UnicodeDecodeError:
            raise WebSocketError("a text message that is not UTF-8") from None

    # Writing and closing.

    def _send(self, opcode: int, payload: bytes) -> None:
        try:
            self.sock.sendall(encode_frame(opcode, payload))
        except OSError as error:
            self.closed = True
            raise ConnectionClosed(None, str(error)) from None

    def send_text(self, text: str) -> None:
        if self.closed:
            raise ConnectionClosed(None, "already closed")
        data = text.encode("utf-8")
        if len(data) > self.max_message:
            raise WebSocketError(f"a message over the limit of {self.max_message} bytes")
        self._send(OP_TEXT, data)

    def settimeout(self, seconds: Optional[float]) -> None:
        self.sock.settimeout(seconds)

    def _shutdown(self) -> None:
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed:
            return
        try:
            self._send(OP_CLOSE, struct.pack("!H", code) + reason.encode("utf-8")[:120])
        except (OSError, WebSocketError):
            pass
        self._shutdown()

    def __enter__(self) -> "WebSocket":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
