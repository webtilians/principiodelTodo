"""W9 pilot: one shared inference lane, separate tenant admission and requests.

No memory access, persistent prompts, paid API routing or worker execution.
Each authenticated account can have at most one outstanding request.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request
import urllib.error
import uuid

MAX_BODY = 256 * 1024
MAX_REPLY = 1024 * 1024
MAX_WAITERS = 24
MAX_ACCOUNTS = 256
MAX_MODELS = 8
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,119}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{43,128}")
HEX = re.compile(r"[a-f0-9]{64}")


class Refused(ValueError):
    def __init__(self, status, code):
        super().__init__(code)
        self.status, self.code = status, code


def integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("invalid integer")
    return value


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("invalid identifier")
    return value


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("invalid JSON number")))


@dataclass(frozen=True)
class Model:
    backend_model: str
    port: int
    max_input_bytes: int
    max_output_tokens: int


class Config:
    def __init__(self, data):
        if not isinstance(data, dict) or set(data) not in ({"models", "accounts"}, {"models", "accounts", "quotas"}):
            raise ValueError("invalid config")
        models, accounts = data["models"], data["accounts"]
        if not isinstance(models, dict) or not 1 <= len(models) <= MAX_MODELS:
            raise ValueError("invalid model catalogue")
        if not isinstance(accounts, dict) or not 1 <= len(accounts) <= MAX_ACCOUNTS:
            raise ValueError("invalid accounts")
        self.models, self.accounts = {}, {}
        for name, entry in models.items():
            identifier(name)
            if not isinstance(entry, dict) or set(entry) != {"backend_model", "port", "max_input_bytes", "max_output_tokens"}:
                raise ValueError("invalid model entry")
            self.models[name] = Model(identifier(entry["backend_model"]), integer(entry["port"], 1024, 65535),
                                      integer(entry["max_input_bytes"], 1, MAX_BODY-4096),
                                      integer(entry["max_output_tokens"], 1, 32768))
        digests = set()
        for account, entry in accounts.items():
            identifier(account)
            if not isinstance(entry, dict) or set(entry) != {"token_sha256", "models"}:
                raise ValueError("invalid account entry")
            digest = entry["token_sha256"]
            allowed = entry["models"]
            if not isinstance(digest, str) or not HEX.fullmatch(digest) or digest in digests:
                raise ValueError("invalid or reused token digest")
            if not isinstance(allowed, list) or not allowed or any(not isinstance(x, str) or x not in self.models for x in allowed):
                raise ValueError("invalid account models")
            digests.add(digest)
            self.accounts[account] = (digest, frozenset(allowed))
        from .shared_inference_quota import Quotas
        self.quotas = Quotas(data["quotas"], self.accounts, self.models) if "quotas" in data else None

    def authenticate(self, header):
        if not isinstance(header, str) or not header.startswith("Bearer "):
            raise Refused(401, "invalid_token")
        token = header[7:]
        if not TOKEN.fullmatch(token):
            raise Refused(401, "invalid_token")
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        found = None
        for account, (expected, _) in self.accounts.items():
            if hmac.compare_digest(digest, expected):
                found = account
        if found is None:
            raise Refused(401, "invalid_token")
        return found

    def request(self, account, data):
        if account not in self.accounts:
            raise Refused(401, "invalid_token")
        if not isinstance(data, dict) or set(data) != {"model", "messages", "max_completion_tokens"}:
            raise Refused(400, "invalid_request")
        alias = data["model"]
        if not isinstance(alias, str) or alias not in self.accounts[account][1]:
            raise Refused(403, "model_not_allowed")
        model = self.models[alias]
        messages = data["messages"]
        if not isinstance(messages, list) or len(messages) not in (1, 2):
            raise Refused(400, "invalid_messages")
        roles = ["user"] if len(messages) == 1 else ["system", "user"]
        size = 0
        for message, role in zip(messages, roles):
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] != role or not isinstance(message["content"], str)):
                raise Refused(400, "invalid_messages")
            try:
                size += len(message["content"].encode("utf-8"))
            except UnicodeError:
                raise Refused(400, "invalid_messages") from None
        try:
            limit = integer(data["max_completion_tokens"], 1, model.max_output_tokens)
        except ValueError:
            raise Refused(400, "invalid_output_limit") from None
        if size > model.max_input_bytes:
            raise Refused(413, "input_limit")
        # Build fresh structures. No sessions, arbitrary URLs, tools, stream,
        # credentials, tenant IDs or cached context from the request.
        return alias, model, {"model": model.backend_model, "messages": [
            {"role": m["role"], "content": m["content"]} for m in messages],
            "max_tokens": limit, "stream": False}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_inference(model, request):
    """Fixed numeric loopback destination; no proxy, remote fallback or retries."""
    url = f"http://127.0.0.1:{model.port}/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request(url, json.dumps(request, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with opener.open(req, timeout=180) as response:
        if response.status != 200:
            raise ValueError("backend unavailable")
        raw = response.read(MAX_REPLY+1)
    if len(raw) > MAX_REPLY:
        raise ValueError("backend response too large")
    return strict_json(raw)


def result(alias, raw, limit):
    """Return only supported fields; never echo backend metadata or errors."""
    if not isinstance(raw, dict) or not isinstance(raw.get("choices"), list) or len(raw["choices"]) != 1:
        raise ValueError("invalid backend response")
    choice = raw["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_REPLY//2:
        raise ValueError("invalid text")
    finish = choice["finish_reason"]
    if finish not in ("stop", "length"):
        raise ValueError("invalid finish reason")
    usage = raw["usage"]
    inp = integer(usage["prompt_tokens"], 0, 10_000_000)
    out = integer(usage["completion_tokens"], 0, limit)
    detail = usage.get("completion_tokens_details") or {}
    thinking = integer(detail.get("reasoning_tokens", 0), 0, out)
    return {"id": "infinito-" + uuid.uuid4().hex, "object": "chat.completion",
            "model": alias, "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                         "finish_reason": finish}],
            "usage": {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp+out,
                      "completion_tokens_details": {"reasoning_tokens": thinking}}}


class Broker:
    """FIFO across accounts, one GPU lane, one outstanding request per account.

    Queue and content only in process memory. No waiting job survives restart.
    The exclusive durable marker prevents automatic reuse after an ambiguous
    backend response or crash. It does not physically cancel backend work.
    """
    def __init__(self, config, state_dir, *, backend=local_inference, wait_seconds=30):
        self.config, self.backend = config, backend
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.marker = self.state_dir / "inference-active"
        self.wait_seconds = wait_seconds
        self.condition = threading.Condition()
        self.pending = deque()
        self.accounts = set()
        self.active = False
        from .shared_inference_quota import Ledger
        self.ledger = Ledger(self.state_dir, config.quotas) if config.quotas is not None else None
        self.blocked = self.marker.exists() or (self.ledger is not None and self.ledger.unresolved())
        self.completed = 0
        self.rejected = 0
        self.uncertain = 0

    def _reserve(self):
        with self.marker.open("xb") as stream:
            stream.write(b"Confirm backend idle before removing this marker.\n")
            stream.flush()
            os.fsync(stream.fileno())
        if os.name != "nt":
            fd = os.open(self.state_dir, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _release(self):
        self.marker.unlink()
        if os.name != "nt":
            fd = os.open(self.state_dir, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def complete(self, account, data):
        alias, model, body = self.config.request(account, data)
        ticket = object()
        deadline = time.monotonic() + self.wait_seconds
        with self.condition:
            if self.blocked:
                raise Refused(503, "reconciliation_required")
            if account in self.accounts or len(self.pending) >= MAX_WAITERS:
                self.rejected += 1
                raise Refused(429, "capacity_before_dispatch")
            self.accounts.add(account)
            self.pending.append(ticket)
            try:
                while self.active or self.pending[0] is not ticket:
                    remaining = deadline-time.monotonic()
                    if self.blocked:
                        raise Refused(503, "reconciliation_required")
                    if remaining <= 0:
                        self.rejected += 1
                        raise Refused(429, "queue_timeout_before_dispatch")
                    self.condition.wait(remaining)
                if self.blocked:
                    raise Refused(503, "reconciliation_required")
                if time.monotonic() >= deadline:
                    self.rejected += 1
                    raise Refused(429, "queue_timeout_before_dispatch")
                self.pending.popleft()
                self.active = True
            except BaseException:
                self.pending.remove(ticket)
                self.accounts.discard(account)
                self.condition.notify_all()
                raise

        success = denied = False
        reservation = None
        try:
            self._reserve()
            if self.ledger is not None:
                # Reserve against both tenant and global limits at the instant
                # of dispatch, not while a request is merely waiting.
                input_bytes = sum(len(m["content"].encode("utf-8")) for m in body["messages"])
                try:
                    reservation = self.ledger.reserve(account, alias, input_bytes, body["max_tokens"])
                except Refused:
                    # A quota denial is definitely pre-dispatch. Preserve the
                    # original status and allow another tenant to take a turn.
                    self._release()
                    denied = True
                    raise
            output = result(alias, self.backend(model, body), body["max_tokens"])
            if self.ledger is not None:
                self.ledger.settle(reservation, output["usage"])
            self._release()
            success = True
            return output
        except Exception as exc:
            if denied:
                raise
            # An ambiguous backend or ledger failure must never release the
            # reservation, dispatch another job or retry inference.
            if reservation is not None:
                try:
                    self.ledger.uncertain(reservation)
                except Exception:
                    pass  # the durable marker still requires reconciliation
            raise Refused(502, "backend_outcome_uncertain") from None
        finally:
            with self.condition:
                self.active = False
                self.accounts.discard(account)
                if success:
                    self.completed += 1
                elif denied:
                    self.rejected += 1
                else:
                    self.blocked = True
                    self.uncertain += 1
                self.condition.notify_all()

    def stats(self):
        # Internal aggregate counters only, never another tenant's request.
        with self.condition:
            return {"active": int(self.active), "queued": len(self.pending),
                    "blocked": self.blocked, "completed": self.completed,
                    "rejected": self.rejected, "uncertain": self.uncertain}
