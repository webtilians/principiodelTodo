"""W5a: worker communication client, with a bounded, read-only review pilot.

The only built-in capability is code.review (static Python syntax and content
hashes). No subprocess, source upload, package installation, LLM or code changes.
A real Claude Code executor must implement a stronger cancellation boundary.
"""
from __future__ import annotations

import argparse
import ast
import getpass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import ssl
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass

PATH = "/api/workers/v1"
LEASE = 30
RENEW = 5
TIMEOUT = 4
POLL = 10
MAX_RESPONSE = 32768
MAX_FILE = 256 * 1024
MAX_FILES = 20
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,119}")
JOB = re.compile(r"[a-f0-9]{32}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{32,128}")


class Halt(RuntimeError):
    """The client must stop polling; an owner may need to reconcile a job."""


class Temporary(RuntimeError):
    """The transport may have lost an acknowledgement; never replay a claim."""


class Refused(RuntimeError):
    """A job is outside the locally approved capability or project."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def endpoint(issuer):
    if not isinstance(issuer, str) or any(c.isspace() or ord(c) < 32 for c in issuer):
        raise ValueError("invalid issuer")
    parsed = urllib.parse.urlsplit(issuer)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment or "\\" in issuer):
        raise ValueError("use an explicitly trusted HTTPS origin")
    return issuer.rstrip("/") + PATH


class Transport:
    def __init__(self, issuer, token):
        self.url = endpoint(issuer)
        if not isinstance(token, str) or not TOKEN.fullmatch(token):
            raise ValueError("invalid worker credential")
        self._token = token
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()))

    def call(self, action, **args):
        body = json.dumps({"action": action, **args}, allow_nan=False).encode()
        request = urllib.request.Request(self.url, body, method="POST",
                                         headers={"Authorization": "Bearer " + self._token,
                                                  "Content-Type": "application/json",
                                                  "Accept": "application/json"})
        try:
            with self.opener.open(request, timeout=TIMEOUT) as response:
                if response.status != 200:
                    raise Halt("unexpected server response")
                data = response.read(MAX_RESPONSE + 1)
                if len(data) > MAX_RESPONSE:
                    raise Halt("response exceeds protocol limit")
                result = json.loads(data)
                if not isinstance(result, dict):
                    raise Halt("invalid server response")
                return result
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            if code == 429:
                raise Temporary("server rate limit") from None
            if 500 <= code < 600:
                raise Temporary("server unavailable") from None
            raise Halt("server refused worker request") from None
        except (OSError, ValueError, RecursionError, http.client.HTTPException):
            raise Temporary("connection or protocol failure") from None


@dataclass(frozen=True)
class Project:
    root: Path
    files: tuple[str, ...]


class StaticReview:
    """Read files explicitly chosen by the local owner, never paths from a job.

    Trusted local filesystem only. No symlink traversal, special files, Python
    imports or execution. A malicious concurrent local filesystem writer is not
    a supported trust boundary; production agents require OS sandboxing.
    """
    def __init__(self, projects, artifacts):
        self.projects = {}
        self.artifacts = Path(artifacts).resolve()
        for name, project in projects.items():
            if not isinstance(name, str) or not ID.fullmatch(name):
                raise ValueError("invalid project identifier")
            root = Path(project.root).resolve(strict=True)
            files = project.files
            if not root.is_dir() or not 1 <= len(files) <= MAX_FILES or len(set(files)) != len(files):
                raise ValueError("invalid local project")
            if self.artifacts == root or root in self.artifacts.parents:
                raise ValueError("artifact directory must be outside the worktree")
            for value in files:
                path = Path(value)
                if (not isinstance(value, str) or path.is_absolute() or path.drive
                        or not path.parts or ".." in path.parts or path.suffix != ".py"):
                    raise ValueError("only explicitly named relative Python files")
            self.projects[name] = Project(root, tuple(files))

    def _read(self, root, relative, checkpoint):
        path = root / relative
        if any(part.is_symlink() for part in (path, *path.parents) if part != root and root in part.parents):
            raise Refused("symlink is not allowed")
        resolved = path.resolve(strict=True)
        if root not in resolved.parents or not resolved.is_file():
            raise Refused("file outside allowed project")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(resolved, flags)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise Refused("not a regular file")
            data = bytearray()
            while True:
                checkpoint()
                chunk = stream.read(16384)
                data.extend(chunk)
                if len(data) > MAX_FILE:
                    raise Refused("file too large")
                if not chunk:
                    break
        return bytes(data)

    def run(self, job, checkpoint):
        spec = job["spec"]
        if spec["capability"] not in ("code.review", "code.static_review") or spec["project"] not in self.projects:
            raise Refused("job not locally allowed")
        project = self.projects[spec["project"]]
        rows = []
        for relative in project.files:
            checkpoint()
            data = self._read(project.root, relative, checkpoint)
            try:
                # ast.parse parses but does not import or execute source.
                ast.parse(data, filename="source.py")
                syntax = "valid"
            except (SyntaxError, ValueError, RecursionError):
                syntax = "invalid"
            rows.append({"file": relative, "sha256": hashlib.sha256(data).hexdigest(), "syntax": syntax})
        checkpoint()
        artifact = json.dumps({"job": job["id"], "fence": job["fence"], "files": rows},
                              sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(artifact).hexdigest()
        self.artifacts.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".review-", dir=self.artifacts)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(artifact)
                out.flush()
                os.fsync(out.fileno())
            checkpoint()
            os.replace(name, self.artifacts / (digest + ".json"))
        finally:
            if os.path.exists(name):
                os.unlink(name)
        checkpoint()
        outcome = "completed" if all(row["syntax"] == "valid" for row in rows) else "failed"
        return outcome, "sha256:" + digest


def validate_job(job, worker):
    if (not isinstance(job, dict) or not isinstance(job.get("id"), str) or not JOB.fullmatch(job["id"])
            or job.get("worker") != worker or job.get("state") != "running"
            or type(job.get("fence")) is not int or not 1 <= job["fence"] <= 2**53 - 1
            or type(job.get("lease_until")) is not int or type(job.get("changed")) is not int
            or not isinstance(job.get("spec"), dict)):
        raise Halt("invalid claimed job")
    spec = job["spec"]
    expected = {"capability", "project", "trigger", "priority", "not_before", "dependencies", "task_id"}
    if (not expected <= set(spec) or set(spec) - expected - {"prepare_digest", "policy_id", "assigned_worker"}) or not all(isinstance(spec.get(k), str) and ID.fullmatch(spec[k])
                                       for k in ("capability", "project")):
        raise Halt("invalid claimed job specification")
    if ("policy_id" in spec or "assigned_worker" in spec) and (
            spec.get("assigned_worker") != worker or spec["capability"] != "code.static_review"
            or not isinstance(spec.get("policy_id"), str) or not ID.fullmatch(spec["policy_id"])):
        raise Halt("invalid autonomous job scope")
    if "prepare_digest" in spec and (spec["capability"] != "code.prepare" or not isinstance(spec["prepare_digest"], str)
                                     or not re.fullmatch(r"[a-f0-9]{64}", spec["prepare_digest"])):
        raise Halt("invalid preparation digest")


class Client:
    def __init__(self, transport, worker, adapter, *, clock=time.monotonic, stop=None):
        if not isinstance(worker, str) or not JOB.fullmatch(worker):
            raise ValueError("invalid worker id")
        self.transport, self.worker, self.adapter = transport, worker, adapter
        self.clock = clock
        self.stop = stop or threading.Event()

    def once(self):
        """One claim and at most one execution. Ambiguous claim stops the client."""
        if self.stop.is_set():
            return False
        started = self.clock()
        try:
            claim = {"lease_seconds": LEASE}
            target = getattr(self.adapter, "job_id", None)
            if target is not None:
                claim["job_id"] = target
            reply = self.transport.call("claim", **claim)
        except Temporary:
            raise Halt("claim acknowledgement uncertain; inspect queue") from None
        if "job" not in reply:
            raise Halt("invalid claim response")
        job = reply["job"]
        if job is None:
            return False
        validate_job(job, self.worker)
        duration = job["lease_until"] - job["changed"]
        if not 0 < duration <= LEASE:
            raise Halt("invalid initial lease")
        deadline = started + duration - 1
        next_renew = started + RENEW
        identity = {"job": job["id"], "fence": job["fence"]}

        def checkpoint():
            nonlocal deadline, next_renew
            now = self.clock()
            if self.stop.is_set() or now >= deadline:
                raise Halt("work stopped or lease expired")
            if now < next_renew:
                return
            try:
                reply = self.transport.call("heartbeat", **identity, lease_seconds=LEASE)
            except Temporary:
                raise Halt("heartbeat uncertain; stop work") from None
            until, server_now = reply.get("lease_until"), reply.get("server_now")
            if type(until) is not int or type(server_now) not in (int, float):
                raise Halt("invalid heartbeat")
            duration = until - server_now
            if not 0 < duration <= LEASE:
                raise Halt("invalid renewed lease")
            deadline = now + duration - 1
            next_renew = now + RENEW
            if self.stop.is_set() or self.clock() >= deadline:
                raise Halt("renewed lease elapsed")

        # Revalidate with the server before the first operation, even if a
        # claim was returned very close to revocation or expiry.
        next_renew = started
        checkpoint()
        try:
            outcome, artifact = self.adapter.run(job, checkpoint)
        except (Refused, OSError, ValueError):
            outcome, artifact = "failed", None
        # Halt exceptions deliberately propagate: a cancelled/uncertain job
        # cannot be reported as success. No retry of the actual operation.
        checkpoint()
        payload = {**identity, "outcome": outcome, "artifact": artifact}
        for attempt in range(3):
            if self.stop.is_set():
                raise Halt("report interrupted; inspect queue")
            # An identical report may safely be retried after lost ACK. No
            # heartbeat here: a successfully recorded report is no longer running.
            try:
                reply = self.transport.call("report", **payload)
            except Temporary:
                if attempt == 2 or self.stop.wait(1):
                    raise Halt("report acknowledgement uncertain; inspect queue") from None
                continue
            row = reply.get("job")
            if (not isinstance(row, dict) or row.get("id") != job["id"]
                    or row.get("worker") != self.worker or row.get("fence") != job["fence"]
                    or row.get("state") not in ("review", "succeeded", "failed", "uncertain")
                    or row.get("result") != {"outcome": outcome, "artifact": artifact}):
                raise Halt("invalid report acknowledgement")
            return True
        raise Halt("report not acknowledged")

    def serve(self):
        while not self.stop.is_set():
            self.once()
            self.stop.wait(POLL)


def load_config(path):
    """Explicit local config. Never consume a server-provided config or token."""
    with Path(path).open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("configuration too large")
    return config_from_data(json.loads(raw))


def config_from_data(data):
    if not isinstance(data, dict) or set(data) != {"issuer", "worker", "projects", "artifacts"}:
        raise ValueError("unexpected config fields")
    endpoint(data["issuer"])
    if not isinstance(data["worker"], str) or not JOB.fullmatch(data["worker"]):
        raise ValueError("invalid worker id")
    if not isinstance(data["projects"], dict) or not 1 <= len(data["projects"]) <= 20:
        raise ValueError("invalid projects")
    projects = {}
    for name, p in data["projects"].items():
        if (not isinstance(p, dict) or set(p) != {"root", "files"} or not isinstance(p["files"], list)
                or not isinstance(p["root"], str) or not Path(p["root"]).is_absolute()
                or any(not isinstance(v, str) for v in p["files"])):
            raise ValueError("invalid project configuration")
        projects[name] = Project(Path(p["root"]), tuple(p["files"]))
    if not isinstance(data["artifacts"], str) or not Path(data["artifacts"]).is_absolute():
        raise ValueError("artifact path must be absolute")
    return data["issuer"], data["worker"], StaticReview(projects, data["artifacts"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="local owner-approved configuration file (no credential)")
    parser.add_argument("--once", action="store_true", help="claim at most one read-only review")
    parser.add_argument("--claude-exe", help="absolute native Claude Code binary for a one-shot model review")
    parser.add_argument("--budget-usd", type=float, help="explicit estimated spend cap for the Claude run")
    parser.add_argument("--allow-source-upload", action="store_true",
                        help="allow selected project source to be sent to the configured Claude provider")
    parser.add_argument("--prepare-manifest", help="locally reviewed, immutable code.prepare manifest")
    parser.add_argument("--job-id", help="exact approved code.prepare job ID")
    parser.add_argument("--git-exe", help="absolute native Git binary for base verification")
    args = parser.parse_args(argv)
    if args.prepare_manifest:
        if not args.claude_exe or not args.job_id or not args.git_exe:
            parser.error("code preparation requires --claude-exe, --job-id and --git-exe")
    elif args.job_id or args.git_exe:
        parser.error("job and Git arguments require --prepare-manifest")
    if args.claude_exe:
        if not args.once or not args.allow_source_upload or args.budget_usd is None:
            parser.error("Claude review requires --once, --allow-source-upload and --budget-usd")
    elif args.allow_source_upload or args.budget_usd is not None:
        parser.error("model review flags require --claude-exe")
    try:
        issuer, worker, adapter = load_config(args.config)
        if args.claude_exe:
            # Lazy import keeps the deterministic default independent of Claude.
            # The one-shot opt-in is not permanent consent to send source/spend.
            if __package__:
                from .worker_claude import ClaudeReview
            else:
                raise ValueError("run the worker as a package module")
            if args.prepare_manifest:
                from .worker_prepare import Prepare, load_manifest
                approved = load_manifest(args.prepare_manifest)
                if (approved["worker"] != worker or args.budget_usd != approved["budget_cents"] / 100):
                    raise ValueError("worker and budget must match approved manifest")
                adapter = Prepare(adapter, args.claude_exe, args.git_exe, approved, args.job_id)
            else:
                adapter = ClaudeReview(adapter, args.claude_exe, args.budget_usd)
        # Pilot only: credential entered interactively, not CLI args, environment,
        # config, or stored on disk. Desktop must supply an OS credential store.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            token = getpass.getpass("Worker credential: ")
        client = Client(Transport(issuer, token), worker, adapter)
        del token
        if args.once:
            client.once()
        else:
            client.serve()
        return 0
    except KeyboardInterrupt:
        return 130
    except (Halt, OSError, ValueError, TypeError, KeyError, AttributeError, getpass.GetPassWarning):
        # Deliberately don't print exceptions that could contain sensitive data.
        print("Worker stopped. Check the owner queue before restarting.")
        return 1


if __name__ == "__main__":
    # Keep exception and adapter classes identical when executed with -m.
    from .worker_client import main as package_main
    raise SystemExit(package_main())
