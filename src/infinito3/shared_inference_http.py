"""Opt-in, independent W9 inference HTTP service.

Deploy a single instance behind a TLS reverse proxy. No memory/worker OAuth
scope is accepted; manually issued inference credentials authorize this lane.
"""
import argparse
import json
import sqlite3
from contextlib import contextmanager
import os
from pathlib import Path
import threading
import stat

from .shared_inference import Broker, Config, Refused, MAX_BODY, MAX_WAITERS, strict_json


def app_for(broker):
    import anyio
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.requests import ClientDisconnect
    from starlette.routing import Route

    ingress = threading.BoundedSemaphore(MAX_WAITERS + 1)

    def answer(body, status=200):
        return JSONResponse(body, status_code=status, headers={"Cache-Control":"no-store",
                           "X-Content-Type-Options":"nosniff"})

    def error(status, code):
        return answer({"error": {"code": code, "message": code}}, status)

    async def complete(request):
        try:
            account = broker.config.authenticate(request.headers.get("authorization"))
        except Refused as exc:
            return error(exc.status, exc.code)
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            return error(415, "json_required")
        if not ingress.acquire(blocking=False):
            return error(429, "capacity_before_dispatch")
        try:
            raw = bytearray()
            try:
                with anyio.fail_after(10):
                    async for chunk in request.stream():
                        if len(raw) + len(chunk) > MAX_BODY:
                            return error(413, "body_limit")
                        raw.extend(chunk)
                data = strict_json(bytes(raw))
            except (ValueError, UnicodeError, RecursionError, ClientDisconnect):
                return error(400, "invalid_json")
            except TimeoutError:
                return error(408, "request_timeout")
            try:
                # Do not abandon an executing thread on cancellation: its
                # capacity remains reserved until the backend returns.
                output = await anyio.to_thread.run_sync(broker.complete, account, data)
                return answer(output)
            except Refused as exc:
                return error(exc.status, exc.code)
        finally:
            ingress.release()

    async def usage(request):
        try:
            account = broker.config.authenticate(request.headers.get("authorization"))
        except Refused as exc:
            return error(exc.status, exc.code)
        if broker.ledger is None:
            return error(503, "usage_unavailable")
        if not ingress.acquire(blocking=False):
            return error(429, "capacity_before_dispatch")
        try:
            report = await anyio.to_thread.run_sync(broker.ledger.usage, account)
            return answer(report)
        except Refused as exc:
            return error(exc.status, exc.code)
        except (OSError, sqlite3.Error, ValueError, KeyError):
            return error(503, "usage_unavailable")
        finally:
            ingress.release()

    return Starlette(routes=[Route("/v1/chat/completions", complete, methods=["POST"]),
                             Route("/v1/infinito/usage", usage, methods=["GET"])])


@contextmanager
def single_instance(folder):
    """Linux deployment lock. The operator must use one private state directory
    for the entire GPU lane, and no other process may call its model backends."""
    import fcntl
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("state directory permissions")
    fd = os.open(folder / "service.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--port", type=int, default=8792)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--show-global-usage", action="store_true",
                           help="local operator report while service is stopped")
    operation.add_argument("--reconcile-backend-idle", action="store_true",
                           help="attest all backends stopped/idle; retain unresolved consumption")
    args = parser.parse_args(argv)
    if os.environ.get("INFINITO_SHARED_INFERENCE_ENABLED") != "1":
        parser.error("shared inference is disabled")
    if os.name != "posix":
        parser.error("the shared inference server pilot requires a POSIX host")
    if not 1024 <= args.port <= 65535:
        parser.error("invalid port")
    try:
        # Separate process; operator-only file, no tokens or configuration
        # dumps in errors. POSIX file must not be group/world accessible.
        info = args.config.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("configuration permissions")
        with args.config.open("rb") as stream:
            raw = stream.read(262145)
        if len(raw) > 262144:
            raise ValueError("configuration too large")
        config = Config(strict_json(raw))
        if config.quotas is None:
            parser.error("W10 requires explicit account and global quotas")
        import uvicorn
        with single_instance(args.state):
            broker = Broker(config, args.state)
            if args.show_global_usage:
                print(json.dumps(broker.ledger.usage(None), ensure_ascii=False))
                return 0
            if args.reconcile_backend_idle:
                count = broker.ledger.reconcile()
                if broker.marker.exists():
                    broker._release()
                print(f"Closed {count} uncertain reservations; no consumption refunded.")
                return 0
            if broker.blocked:
                parser.error("backend reconciliation required")
            uvicorn.run(app_for(broker), host="127.0.0.1", port=args.port, workers=1,
                        access_log=False, proxy_headers=False, log_level="warning")
    except (ValueError, OSError, RecursionError, sqlite3.Error):
        parser.error("invalid configuration, state unavailable or another instance is active")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
