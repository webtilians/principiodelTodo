"""W8: separately authorized device check-in, not physical device control.

Existing sensor credentials cannot claim jobs by themselves. A dedicated
device-worker grant and a live device OAuth access grant must both match the
owner's account, connected device identity and current registry entry.
"""
from . import remote_device_api
from .worker_orchestrator import Refused, _token
import uuid

CAPABILITY = "device.check_in"
GRANT = "device-worker-v1"
PATH = "/api/devices/v1/work"
PROJECT_PREFIX = "device:"
TOKEN_SECONDS = 30 * 24 * 60 * 60


def project(worker):
    return PROJECT_PREFIX + _token(worker)


def enrollment(accounts, grants, identity, repository, device_client):
    _token(device_client)
    if remote_device_api.is_shortcuts(device_client):
        # A send key's device only sends notifications: it has no sign-in that could ever check in for work.
        raise Refused("device sign-in unavailable")
    account, key = identity["account"], identity["key"]
    live = next((app for app in grants.apps_of(account) if app["client_id"] == device_client
                 and remote_device_api.is_device(app["scopes"])), None)
    if live is None:
        raise Refused("device sign-in unavailable")
    entry = remote_device_api.read(accounts.memory_folder(account), key, account)["devices"].get(device_client)
    if not isinstance(entry, dict) or not entry.get("device_id"):
        raise Refused("device has not registered its identity")
    device_id = _token(entry["device_id"])
    worker = uuid.uuid4().hex
    repository.register(account, worker, [CAPABILITY], [project(worker)])
    token = grants.issue(GRANT, client_id=worker, seconds=TOKEN_SECONDS, account=account,
                         # The grant wraps the same derived orchestration key,
                         # never the account's memory key.
                         key=repository.key, data={"device_client": device_client, "device_id": device_id})
    return {"worker": worker, "project": project(worker), "token": token, "expires_in": TOKEN_SECONDS}


def authorize(accounts, grants, worker_token, device_token):
    if not worker_token or not device_token:
        return None
    worker = grants.find(GRANT, worker_token)
    device = grants.find("access", device_token)
    if not worker or not device or worker["key"] is None or device["key"] is None:
        return None
    if worker["account"] != device["account"] or not accounts.exists(worker["account"]):
        return None
    if not remote_device_api.is_device((device["data"] or {}).get("scopes")):
        return None
    binding = worker["data"]
    if binding.get("device_client") != device["client_id"]:
        return None
    account = device["account"]
    entry = remote_device_api.read(accounts.memory_folder(account), device["key"], account)["devices"].get(device["client_id"])
    if not entry or not binding.get("device_id") or entry.get("device_id") != binding["device_id"]:
        return None
    # Confirm the derived worker key belongs to this live account too.
    from .remote_workers import worker_key
    import hmac
    if not hmac.compare_digest(worker["key"], worker_key(device["key"])):
        return None
    return worker


def action(repository, identity, data):
    account, worker = identity["account"], identity["client_id"]
    verb = data.get("action")
    args = {k: v for k, v in data.items() if k != "action"}
    from .remote_workers import _fields
    if verb == "claim":
        _fields(args, (), ("lease_seconds", "job_id"))
        return {"job": repository.claim(account, worker, **args)}
    if verb == "heartbeat":
        _fields(args, ("job", "fence"), ("lease_seconds",))
        import time
        return {"lease_until": repository.heartbeat(account, worker, **args), "server_now": time.time()}
    if verb == "report":
        _fields(args, ("job", "fence", "outcome"), ("artifact",))
        # Check-in reports are only a bounded acknowledgement, never arbitrary
        # sensor readings, arbitrary text, or claims about a physical effect.
        if args["outcome"] not in ("completed", "failed", "unknown") or args.get("artifact") is not None:
            raise Refused("invalid device check-in result")
        return {"job": repository.report(account, worker, **args)}
    raise Refused("unknown device action")
