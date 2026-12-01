"""W4: separate, least-privilege owner and worker API, disabled by default.

Owner uses the existing password-authenticated portal session and CSRF token.
A worker uses a dedicated expiring grant, never an OAuth memory access token.
Neither account nor worker identity is accepted from a worker's JSON.
"""
import hashlib
import hmac
import ipaddress
import json
import math
import os
import time
import uuid

from .remote_devices import Throttle
from .remote_workers_store import SealedOrchestrator
from .worker_orchestrator import Refused
from . import remote_device_workers as device_workers

OWNER_PATH = "/memory/workers/v1"
WORKER_PATH = "/api/workers/v1"
GRANT = "worker-v1"
TOKEN_SECONDS = 30 * 24 * 60 * 60
MAX_BODY = 8192

# P1 allowances, per sliding hour (docs/INFINITO_WORKER_AUTH_W4_2026-11-29.md, "Rate limits").
# A W5 client polls every 10 s when idle (360 an hour) and renews its lease every 5 s while
# it runs a job (720 an hour). A 429 on a heartbeat makes it stop the job, so a well-behaved
# worker must never come near its allowance.
WORKER_PER_HOUR = 1800  # each worker ID: the worker and device routes together
OWNER_PER_HOUR = 600  # each account's owner API, portal page and MCP worker tools together
ACCOUNT_PER_HOUR = 7200  # everything one account sends to the worker routes and tools
FAILURES_PER_HOUR = 30  # failed credentials per client address before it is refused unchecked
MAX_ADDRESSES = 10000  # client addresses remembered for failures; the least recent go first


class Window(Throttle):
    """remote_devices.Throttle without a minimum gap, which also says when the next call fits."""

    def __init__(self, clock, per_hour):
        super().__init__(clock, min_gap=0, per_hour=per_hour)

    def _kept(self, key, now):
        kept = [moment for moment in self.times.get(key, []) if now - moment < 3600]
        if kept:
            self.times[key] = kept
        else:
            self.times.pop(key, None)
        return kept

    def wait(self, key):
        """Seconds until a call fits in the hour again; 0 when one fits now."""
        now = self.clock()
        with self.lock:
            kept = self._kept(key, now)
            if len(kept) < self.per_hour:
                return 0
            return max(1, math.ceil(3600 - (now - kept[-self.per_hour])))

    def note(self, key):
        """Record one failure: at most per_hour moments per key and MAX_ADDRESSES keys."""
        now = self.clock()
        with self.lock:
            kept = self._kept(key, now)
            self.times[key] = (kept + [now])[-self.per_hour:]
            if len(self.times) > MAX_ADDRESSES:
                for stale in [k for k, moments in self.times.items() if now - moments[-1] >= 3600]:
                    del self.times[stale]
            if len(self.times) > MAX_ADDRESSES:
                least_recent = sorted(self.times, key=lambda k: self.times[k][-1])
                for gone in least_recent[:len(self.times) - MAX_ADDRESSES * 9 // 10]:
                    del self.times[gone]


class Limits:
    """One for the whole server: the worker and device routes, the owner API, the portal page and
    the MCP worker tools all draw on it, so a second way in is not a second allowance. It lives in
    the process memory, like remote_devices.Pace: a restart starts every count again."""

    def __init__(self, clock=time.monotonic, *, worker=WORKER_PER_HOUR, owner=OWNER_PER_HOUR,
                 account=ACCOUNT_PER_HOUR, failures=FAILURES_PER_HOUR):
        self.workers, self.owners = Window(clock, worker), Window(clock, owner)
        self.accounts, self.failures = Window(clock, account), Window(clock, failures)

    @staticmethod
    def _take(*buckets):
        # The narrower bucket first: a worker over its own allowance does not spend its
        # account's, so it cannot crowd out the account's other workers.
        for window, key in buckets:
            if not window.allow(key):
                return window.wait(key) or 1
        return 0

    def worker(self, account, worker):
        """0 if this worker may go on now, else the seconds to wait."""
        return self._take((self.workers, account + "\n" + worker), (self.accounts, account))

    def owner(self, account):
        """0 if the account's owner side (API, page, MCP tools) may go on now, else the seconds to wait."""
        return self._take((self.owners, account), (self.accounts, account))

    def blocked(self, address):
        """Seconds before any credential from this address is checked again; 0 if it may be now."""
        return self.failures.wait(address)

    def failed(self, address):
        self.failures.note(address)


def address_of(request):
    """Whom failures are counted against: the client address, with an IPv6 /64 as one."""
    from .remote_accounts import client_address
    host = client_address(request)
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "host:" + host[:64]
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def allowed_accounts():
    """INFINITO_WORKERS_ACCOUNTS: the accounts that may use workers, separated by commas. Empty or unset: none."""
    raw = os.environ.get("INFINITO_WORKERS_ACCOUNTS", "")
    return frozenset(name.strip().lower() for name in raw.split(",") if name.strip())


def allowed(account):
    """Whether this account may see and use the worker routes, page and MCP tools (P3)."""
    return isinstance(account, str) and account in allowed_accounts()


def enabled(issuer):
    """Workers are mounted only with an HTTPS issuer, INFINITO_WORKERS_ENABLED=1 and at least one allowed account."""
    return bool(issuer and issuer.startswith("https://")
                and os.environ.get("INFINITO_WORKERS_ENABLED") == "1" and allowed_accounts())


def worker_key(memory_key):
    """The worker's grant wraps only the orchestration key, never the memory key."""
    return hmac.new(memory_key, b"infinito worker repository v1", hashlib.sha256).digest()


def store(accounts, identity, *, worker=False):
    key = identity["key"] if worker else worker_key(identity["key"])
    return SealedOrchestrator(accounts.memory_folder(identity["account"]), key, identity["account"])


def _fields(data, required=(), optional=()):
    if (not isinstance(data, dict) or set(required) - set(data)
            or set(data) - set(required) - set(optional)):
        raise Refused("invalid fields")
    return data


def propose(repository, account, data):
    _fields(data, ("request_key", "capability", "project"),
            ("trigger", "priority", "not_before", "dependencies", "task_id", "prepare_digest"))
    return repository.propose(account, **data)


def owner_action(accounts, grants, identity, data):
    repository = store(accounts, identity)
    account = identity["account"]
    action = data.get("action")
    args = {k: v for k, v in data.items() if k != "action"}
    if action == "enroll_device":
        _fields(args, ("device_client",))
        return device_workers.enrollment(accounts, grants, identity, repository, args["device_client"])
    if action == "enroll":
        _fields(args, ("capabilities", "projects"))
        if device_workers.CAPABILITY in args["capabilities"] or any(str(p).startswith("device:") for p in args["projects"]):
            raise Refused("use dedicated device enrollment")
        worker = uuid.uuid4().hex
        repository.register(account, worker, args["capabilities"], args["projects"])
        # Only returned on enrolment; if the response is lost, revoke that worker
        # and enrol another. Never issue another credential for the same ID.
        token = grants.issue(GRANT, client_id=worker, seconds=TOKEN_SECONDS,
                             account=account, key=worker_key(identity["key"]))
        return {"worker": worker, "token": token, "expires_in": TOKEN_SECONDS}
    if action == "propose":
        return {"job": propose(repository, account, args)}
    if action == "feedback":
        _fields(args, ("job", "reason"), ("model", "cost_cents"))
        return {"feedback": repository.record_feedback(account, **args)}
    if action == "recommend":
        _fields(args, ("project", "capability"))
        return repository.recommend(account, args["project"], args["capability"])
    if action == "create_policy":
        _fields(args, ("policy", "spec"))
        return {"policy": repository.create_policy(account, args["policy"], args["spec"])}
    if action == "revoke_policy":
        _fields(args, ("policy",))
        repository.revoke_policy(account, args["policy"])
        return {"revoked": True}
    if action == "revoke":
        _fields(args, ("worker",))
        repository.revoke(account, args["worker"])
        # Registry revocation happens first; a crash before grant deletion still
        # blocks that worker in the state machine.
        grants.drop_worker(account, args["worker"])
        return {"revoked": True}
    if action in ("approve", "cancel"):
        _fields(args, ("job",))
        getattr(repository, action)(account, args["job"])
    elif action in ("verify", "reconcile"):
        field = "accepted" if action == "verify" else "completed"
        _fields(args, ("job", field))
        getattr(repository, action)(account, args["job"], **{field: args[field]})
    elif action == "history":
        _fields(args, ("job",))
        return {"history": repository.history(account, args["job"])}
    else:
        raise Refused("unknown owner action")
    return {"job": repository.get(account, args["job"])}


def worker_action(accounts, identity, data):
    repository = store(accounts, identity, worker=True)
    account, worker = identity["account"], identity["client_id"]
    action = data.get("action")
    args = {k: v for k, v in data.items() if k != "action"}
    if action == "claim":
        _fields(args, (), ("lease_seconds", "job_id"))
        return {"job": repository.claim(account, worker, **args)}
    if action == "heartbeat":
        _fields(args, ("job", "fence"), ("lease_seconds",))
        until = repository.heartbeat(account, worker, **args)
        return {"lease_until": until, "server_now": time.time()}
    if action == "report":
        _fields(args, ("job", "fence", "outcome"), ("artifact",))
        return {"job": repository.report(account, worker, **args)}
    raise Refused("unknown worker action")


def routes(accounts, grants, limits=None):
    """limits is the server's one Limits, shared with the MCP worker tools (remote.py)."""
    import anyio
    from starlette.requests import ClientDisconnect
    from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
    from starlette.routing import Route
    from .remote_memory import COOKIE, SESSION
    from . import remote_workers_page as portal

    limits = limits or Limits()

    def answer(body, status=200, retry=None):
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                   "Referrer-Policy": "no-referrer"}
        if retry:
            headers["Retry-After"] = str(retry)
        return JSONResponse(body, status_code=status, headers=headers)

    def too_many(retry):
        # Refused before workers.sealed is opened or written.
        return answer({"error": "rate_limited"}, 429, retry)

    def valid(kind, token):
        found = grants.find(kind, token) if token else None
        if not found or found["key"] is None or not accounts.exists(found["account"]):
            return None
        return found

    async def read(request):
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            return None, answer({"error": "json_required"}, 415)
        raw = bytearray()
        try:
            async for chunk in request.stream():
                if len(raw) + len(chunk) > MAX_BODY:
                    return None, answer({"error": "too_large"}, 413)
                raw.extend(chunk)
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError()
        except (ValueError, UnicodeError, ClientDisconnect, RecursionError):
            return None, answer({"error": "invalid_json"}, 400)
        return data, None

    def run(kind, token, data, csrf=None):
        # Reauthenticate after reading the body, immediately before the repository
        # operation. Registry revocation and execution transitions share a lock.
        identity = valid(kind, token)
        if identity is None:
            return answer({"error": "invalid_token"}, 401)
        if kind == SESSION:
            expected = identity["data"].get("csrf")
            if not isinstance(expected, str) or not csrf or not hmac.compare_digest(
                    expected.encode("utf-8"), csrf.encode("utf-8")):
                return answer({"error": "invalid_csrf"}, 403)
        try:
            result = (owner_action(accounts, grants, identity, data) if kind == SESSION
                      else worker_action(accounts, identity, data))
            return answer(result)
        except (Refused, TypeError, KeyError, OverflowError):
            # Never echo an input, token, internal path or decrypted snapshot.
            return answer({"error": "refused"}, 409)
        except (OSError, ValueError):
            return answer({"error": "repository_unavailable"}, 503)

    def signed_in(request, kind, token):
        """(identity, None) for a valid credential within its allowance, else (None, response).
        A client address with too many failures is refused before its credential is checked."""
        address = address_of(request)
        retry = limits.blocked(address)
        if retry:
            return None, too_many(retry)
        identity = valid(kind, token)
        if identity is None:
            limits.failed(address)
            return None, None
        retry = (limits.owner(identity["account"]) if kind == SESSION
                 else limits.worker(identity["account"], identity["client_id"]))
        return (None, too_many(retry)) if retry else (identity, None)

    async def owner(request):
        token = request.cookies.get(COOKIE, "")
        identity, refusal = signed_in(request, SESSION, token)
        if refusal is not None:
            return refusal
        if not identity:
            return answer({"error": "owner_sign_in_required"}, 401)
        if request.method == "GET":
            def overview():
                current = valid(SESSION, token)
                if not current:
                    return answer({"error": "owner_sign_in_required"}, 401)
                try:
                    return answer({**store(accounts, current).overview(), "csrf": current["data"]["csrf"]})
                except (OSError, ValueError):
                    return answer({"error": "repository_unavailable"}, 503)
            return await anyio.to_thread.run_sync(overview)
        data, error = await read(request)
        if error is not None:
            return error
        return await anyio.to_thread.run_sync(run, SESSION, token, data,
                                              request.headers.get("x-infinito-csrf"))

    async def worker(request):
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        identity, refusal = signed_in(request, GRANT, token)
        if refusal is not None:
            return refusal
        if not identity:
            return answer({"error": "invalid_token"}, 401)
        data, error = await read(request)
        if error is not None:
            return error
        return await anyio.to_thread.run_sync(run, GRANT, token, data)

    async def device_work(request):
        header = request.headers.get("authorization", "")
        device_token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        worker_token = request.headers.get("x-infinito-worker", "")
        address = address_of(request)
        retry = limits.blocked(address)
        if retry:
            return too_many(retry)
        # The device worker's own grant names its account and worker ID: its allowance is
        # spent before the device registry or workers.sealed is opened.
        bound = valid(device_workers.GRANT, worker_token) if device_token else None
        if not bound:
            limits.failed(address)
            return answer({"error": "device_and_worker_credentials_required"}, 401)
        retry = limits.worker(bound["account"], bound["client_id"])
        if retry:
            return too_many(retry)
        data, error = await read(request)
        if error is not None:
            return error

        def act():
            try:
                identity = device_workers.authorize(accounts, grants, worker_token, device_token)
                if identity is None:
                    limits.failed(address)
                    return answer({"error": "invalid_device_binding"}, 401)
                return answer(device_workers.action(store(accounts, identity, worker=True), identity, data))
            except (Refused, TypeError, KeyError, OverflowError):
                return answer({"error": "refused"}, 409)
            except (OSError, ValueError):
                return answer({"error": "repository_unavailable"}, 503)

        return await anyio.to_thread.run_sync(act)

    page_headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                    "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                                               "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"}

    async def manage(request):
        token = request.cookies.get(COOKIE, "")
        identity, refusal = signed_in(request, SESSION, token)
        if refusal is not None:
            return HTMLResponse("Demasiadas peticiones. Espera y vuelve a /memory/workers.", status_code=429,
                                headers={**page_headers, "Retry-After": refusal.headers["retry-after"]})
        if not identity:
            return RedirectResponse("/memory", status_code=303, headers=page_headers)
        csrf, data = None, None
        if request.method == "POST":
            if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/x-www-form-urlencoded":
                return answer({"error": "form_required"}, 415)
            raw = bytearray()
            try:
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > MAX_BODY:
                        return answer({"error": "too_large"}, 413)
                    raw.extend(chunk)
                csrf, data = portal.parse(bytes(raw))
            except (ValueError, KeyError, ClientDisconnect):
                return answer({"error": "invalid_form"}, 400)

        def act():
            identity = valid(SESSION, token)
            if not identity:
                return RedirectResponse("/memory", status_code=303, headers=page_headers)
            expected = identity["data"].get("csrf")
            if not isinstance(expected, str):
                return answer({"error": "invalid_session"}, 401)
            if data is not None and not hmac.compare_digest(expected.encode(), csrf.encode()):
                return answer({"error": "invalid_csrf"}, 403)
            enrollment = recommendation = None
            try:
                if data is not None:
                    result = owner_action(accounts, grants, identity, data)
                    if data["action"] in ("enroll", "enroll_device"):
                        enrollment = result
                    elif data["action"] == "recommend":
                        recommendation = result
                    else:
                        return RedirectResponse(portal.PATH, status_code=303, headers=page_headers)
                overview = store(accounts, identity).overview()
                return HTMLResponse(portal.page(overview, expected, enrollment=enrollment, recommendation=recommendation), headers=page_headers)
            except (Refused, TypeError, KeyError):
                return HTMLResponse("Acción rechazada. Vuelve a /memory/workers.", status_code=409,
                                    headers=page_headers)
            except (OSError, ValueError):
                return HTMLResponse("Servicio no disponible. Revisa el estado antes de repetir.",
                                    status_code=503, headers=page_headers)

        return await anyio.to_thread.run_sync(act)

    def only_allowed(endpoint, credential):
        """P3: an account outside INFINITO_WORKERS_ACCOUNTS finds no route, as if workers were off (404).
        A request without a valid credential goes on to the endpoint, which refuses it as before."""
        async def guarded(request):
            found = credential(request)
            if found is not None and not allowed(found["account"]):
                return PlainTextResponse("Not Found", status_code=404)
            return await endpoint(request)
        return guarded

    def session_of(request):
        return valid(SESSION, request.cookies.get(COOKIE, ""))

    def worker_of(request):
        header = request.headers.get("authorization", "")
        return valid(GRANT, header[7:].strip() if header.lower().startswith("bearer ") else "")

    def device_worker_of(request):
        return valid(device_workers.GRANT, request.headers.get("x-infinito-worker", ""))

    return [Route(OWNER_PATH, only_allowed(owner, session_of), methods=["GET", "POST"]),
            Route(WORKER_PATH, only_allowed(worker, worker_of), methods=["POST"]),
            Route(portal.PATH, only_allowed(manage, session_of), methods=["GET", "POST"]),
            Route(device_workers.PATH, only_allowed(device_work, device_worker_of), methods=["POST"])]
