"""Ephemeral photo requests. No image, job or token enters the memory store or its backups.

Single-process service: jobs disappear on restart. All identifiers are scoped to the authenticated
account and requesting OAuth client, and a claim is bound to the authenticated device client.
"""
import base64
import binascii
import json
import re
import secrets
import threading
import time
from datetime import date, datetime, time as civil_time, timedelta, timezone
from zoneinfo import ZoneInfo
from . import remote_photos, remote_photo_push

TTL = 900
MAX_JOBS = 32
MAX_ACCOUNT_JOBS = 2
MAX_IMAGES = 50
MAX_JPEG = 128 * 1024
MAX_RAM = 32 * 1024 * 1024
PATH = "/api/devices/v1/photo-requests"
MAX_BODY = 180 * 1024


class Invalid(ValueError):
    pass


def interval(day, tz):
    try:
        d = date.fromisoformat(day)
        if d.isoformat() != day:
            raise ValueError()
        zone = ZoneInfo(tz)
        lower = datetime.combine(d, civil_time.min, zone)
        upper = datetime.combine(d + timedelta(days=1), civil_time.min, zone)
        return lower.timestamp(), upper.timestamp()
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise Invalid("invalid_day_or_timezone") from exc


class Requests:
    def __init__(self, clock=time.monotonic, timers=True):
        self.clock = clock
        self.timers = timers
        self.lock = threading.RLock()
        self.jobs = {}

    def _drop(self, job_id):
        with self.lock:
            job = self.jobs.pop(job_id, None)
            if job and job.get("timer"):
                job["timer"].cancel()

    def _prune(self):
        for job_id, job in list(self.jobs.items()):
            if self.clock() >= job["expires"]:
                self._drop(job_id)

    def _find(self, account, job_id, **owner):
        self._prune()
        job = self.jobs.get(job_id)
        if not job or job["account"] != account or any(job.get(k) != v for k, v in owner.items()):
            raise Invalid("not_found_or_expired")
        return job

    def _summary(self, job):
        return {"request_id": job["id"], "state": job["state"], "day": job["day"], "tz": job["tz"],
                "limit": job["limit"], "lower": job["lower"], "upper": job["upper"], "expires_in": max(0, int(job["expires"] - self.clock())),
                "images": [{"ref": ref, "created_at": item[0]} for ref, item in job["images"].items()],
                "skipped": job["skipped"], "truncated": job["truncated"]}

    def create(self, account, requester, day, tz="UTC", limit=20):
        lower, upper = interval(day, tz)
        if not requester or type(limit) is not int or not 1 <= limit <= MAX_IMAGES:
            raise Invalid("invalid_request")
        with self.lock:
            self._prune()
            own = [j for j in self.jobs.values() if j["account"] == account]
            for j in own:
                if j["requester"] == requester and j["day"] == day and j["tz"] == tz and j["limit"] == limit:
                    return self._summary(j)
            if len(own) >= MAX_ACCOUNT_JOBS or len(self.jobs) >= MAX_JOBS:
                raise Invalid("too_many_requests")
            ident = secrets.token_hex(16)
            job = {"id": ident, "account": account, "requester": requester, "device": None,
                   "day": day, "tz": tz, "lower": lower, "upper": upper, "limit": limit,
                   "expires": self.clock() + TTL, "state": "pending", "images": {},
                   "skipped": 0, "truncated": False}
            self.jobs[ident] = job
            if self.timers:
                timer = threading.Timer(TTL, self._drop, args=(ident,))
                timer.daemon = True
                job["timer"] = timer
                timer.start()
            remote_photo_push.wake(account)
            return self._summary(job)

    def poll(self, account, device):
        with self.lock:
            self._prune()
            jobs = [j for j in self.jobs.values() if j["account"] == account and
                    j["state"] in ("pending", "receiving") and j["device"] in (None, device)]
            # Resume the same claimed request before claiming another.
            jobs.sort(key=lambda j: j["device"] is None)
            if not jobs:
                return None
            job = jobs[0]
            job["device"] = device
            job["state"] = "receiving"
            return self._summary(job)

    def upload(self, account, device, job_id, ref, created_at, jpeg):
        if not isinstance(ref, str) or not re.fullmatch(r"[0-9a-f]{16}", ref):
            raise Invalid("invalid_ref")
        try:
            stamp = datetime.fromisoformat(created_at)
            if stamp.tzinfo is None:
                raise ValueError()
            when = stamp.timestamp()
            if not isinstance(jpeg, str) or len(jpeg) > 4 * ((MAX_JPEG + 2) // 3):
                raise ValueError()
            data = base64.b64decode(jpeg, validate=True)
            if not 0 < len(data) <= MAX_JPEG or remote_photos.format_of(data[:16]) != "jpeg":
                raise ValueError()
        except (ValueError, TypeError, OverflowError, binascii.Error) as exc:
            raise Invalid("invalid_image") from exc
        with self.lock:
            job = self._find(account, job_id, device=device)
            if not job["lower"] <= when < job["upper"]:
                raise Invalid("outside_requested_day")
            if ref in job["images"]:
                prior = job["images"][ref]
                if prior[0] != created_at or prior[1] != data:
                    raise Invalid("conflicting_retry")
                return self._summary(job)
            if job["state"] != "receiving" or len(job["images"]) >= job["limit"]:
                raise Invalid("not_receiving_or_full")
            used = sum(len(item[1]) for j in self.jobs.values() for item in j["images"].values())
            if used + len(data) > MAX_RAM:
                raise Invalid("temporary_capacity")
            job["images"][ref] = (created_at, data)
            return self._summary(job)

    def finish(self, account, device, job_id, skipped=0, truncated=False):
        if type(skipped) is not int or not 0 <= skipped <= MAX_IMAGES or type(truncated) is not bool:
            raise Invalid("invalid_completion")
        with self.lock:
            job = self._find(account, job_id, device=device)
            if job["state"] not in ("receiving", "ready"):
                raise Invalid("not_receiving")
            job.update(state="ready", skipped=skipped, truncated=truncated)
            return self._summary(job)

    def status(self, account, requester, job_id):
        with self.lock:
            return self._summary(self._find(account, job_id, requester=requester))

    def fetch(self, account, requester, job_id, ref):
        with self.lock:
            job = self._find(account, job_id, requester=requester)
            if job["state"] != "ready" or ref not in job["images"]:
                raise Invalid("image_not_ready")
            return job["images"][ref]

    def release(self, account, requester, job_id):
        with self.lock:
            self._find(account, job_id, requester=requester)
            self._drop(job_id)
            return {"request_id": job_id, "state": "released"}


# Same process as the account OAuth routes and MCP tools; never persisted.
requests = Requests()


def report(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def error(exc):
    return {"status": "error", "reason": str(exc)}
