"""W5c: one owner-approved code preparation, returned as an isolated patch bundle.

The model has no tools. It proposes replacements for selected existing Python files.
INFINITO validates and writes an inert local artifact, never executes or applies it.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

from .worker_client import ID, JOB, Halt, Refused
from .worker_claude import ClaudeReview, invoke, MAX_INPUT, MAX_OUTPUT

HEX = re.compile(r"[a-f0-9]{64}")
COMMIT = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
FILE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.py")
FIELDS = {"version", "worker", "project", "request_key", "task_id", "base_commit",
          "instructions", "files", "budget_cents"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def manifest(value):
    if not isinstance(value, dict) or set(value) != FIELDS or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("invalid preparation manifest")
    if not isinstance(value["worker"], str) or not JOB.fullmatch(value["worker"]):
        raise ValueError("invalid worker")
    for name in ("project", "request_key", "task_id"):
        if not isinstance(value[name], str) or not ID.fullmatch(value[name]):
            raise ValueError("invalid manifest identifier")
    if not isinstance(value["base_commit"], str) or not COMMIT.fullmatch(value["base_commit"]):
        raise ValueError("invalid base commit")
    if not isinstance(value["instructions"], str) or not value["instructions"].strip() or len(value["instructions"]) > 8000:
        raise ValueError("invalid approved instructions")
    if type(value["budget_cents"]) is not int or not 1 <= value["budget_cents"] <= 500:
        raise ValueError("invalid estimated budget")
    files = value["files"]
    if not isinstance(files, dict) or not 1 <= len(files) <= 20:
        raise ValueError("invalid source allowlist")
    for name, digest in files.items():
        if (not isinstance(name, str) or not FILE.fullmatch(name)
                or any(part.lower() in {".", "..", ".git", ".claude"} for part in PurePosixPath(name).parts)
                or not isinstance(digest, str) or not HEX.fullmatch(digest)):
            raise ValueError("invalid file or hash")
    # Normalize and detach from caller-owned mutable objects.
    return strict_json(canonical(value))


def load_manifest(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("manifest too large")
    return manifest(strict_json(raw))


def manifest_digest(value):
    return sha(canonical(manifest(value)))


def native_binary(path):
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("select an absolute installed Git binary")
    if os.name == "nt" and path.suffix.lower() != ".exe":
        raise ValueError("select native git.exe")
    if os.name != "nt" and not os.access(path, os.X_OK):
        raise ValueError("Git binary is not executable")
    return path.resolve()


def git_read(binary, root, args, checkpoint):
    """Fixed Git object reads on a locally trusted repository. Never fetch or run hooks."""
    checkpoint()
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update({"GIT_OPTIONAL_LOCKS": "0", "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull, "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1"})
    try:
        result = subprocess.run([str(binary), "--no-pager", "-C", str(root), *args],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, env=env, shell=False,
                                timeout=4, check=True)
    except (OSError, subprocess.SubprocessError):
        raise Refused("could not verify Git base") from None
    checkpoint()
    return result.stdout


def verify_base(binary, root, base, sources, checkpoint):
    if git_read(binary, root, ["rev-parse", "--show-toplevel"], checkpoint).decode().strip() == "":
        raise Refused("not a Git repository")
    actual_root = Path(git_read(binary, root, ["rev-parse", "--show-toplevel"], checkpoint).decode().strip()).resolve()
    if actual_root != root:
        raise Refused("project must be the repository root")
    head = git_read(binary, root, ["rev-parse", "--verify", "HEAD"], checkpoint).decode("ascii").strip()
    if head != base:
        raise Refused("base commit changed")
    for name, data in sources.items():
        obj = base + ":" + name
        try:
            size = int(git_read(binary, root, ["cat-file", "-s", obj], checkpoint))
        except ValueError:
            raise Refused("invalid Git object") from None
        if size != len(data):
            raise Refused("file differs from approved Git base")
        if git_read(binary, root, ["cat-file", "blob", obj], checkpoint) != data:
            raise Refused("file differs from approved Git base")


def run_prepare(binary, budget, payload, checkpoint):
    return invoke(binary, budget, payload, checkpoint, mode="prepare")


def replacements(result, originals, budget):
    if not isinstance(result, dict) or set(result) != {"review", "estimated_cost_usd"}:
        raise Halt("invalid model result")
    cost = result["estimated_cost_usd"]
    if type(cost) not in (int, float) or not 0 <= cost <= budget:
        raise Halt("model estimate outside approved limit")
    try:
        data = strict_json(result["review"])
    except (ValueError, TypeError, RecursionError):
        raise Halt("invalid replacement JSON") from None
    if not isinstance(data, dict) or set(data) != {"replacements"} or not isinstance(data["replacements"], list):
        raise Halt("invalid replacement format")
    rows = data["replacements"]
    if not 1 <= len(rows) <= len(originals):
        raise Halt("no valid changes")
    changed = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"file", "source"}:
            raise Halt("invalid replacement")
        name, source = row["file"], row["source"]
        if not isinstance(name, str) or name not in originals or name in changed or not isinstance(source, str):
            raise Halt("replacement outside approved file set")
        if len(source.encode("utf-8")) > MAX_INPUT or source == originals[name] or "\0" in source:
            raise Halt("invalid replacement source")
        try:
            ast.parse(source, filename="candidate.py")
        except (SyntaxError, ValueError, RecursionError):
            raise Halt("candidate syntax invalid") from None
        changed[name] = source
    return changed, cost


class Prepare(ClaudeReview):
    def __init__(self, base, binary, git, approved, job_id, *, runner=run_prepare, verifier=verify_base):
        self.approved = manifest(approved)
        if not isinstance(job_id, str) or not JOB.fullmatch(job_id):
            raise ValueError("select the exact approved job ID")
        self.job_id = job_id
        budget = self.approved["budget_cents"] / 100
        super().__init__(base, binary, budget, runner=runner)
        self.git = native_binary(git)
        self.verifier = verifier
        self.digest = manifest_digest(self.approved)
        project = self.projects.get(self.approved["project"])
        if project is None or set(project.files) != set(self.approved["files"]):
            raise ValueError("local project allowlist must exactly match approved manifest")

    def _reserve(self, job):
        # Persist before inference. A failed/ambiguous run consumes this exact
        # local authorization too; never delete this marker automatically.
        self.artifacts.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.artifacts / ("prepare-" + self.digest + ".reserved")
        try:
            with path.open("xb") as out:
                out.write(canonical({"manifest": self.digest, "job": job["id"],
                                     "budget_cents": self.approved["budget_cents"]}))
                out.flush()
                os.fsync(out.fileno())
            if os.name != "nt":
                fd = os.open(self.artifacts, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except FileExistsError:
            raise Halt("preparation already reserved; inspect previous outcome") from None

    def run(self, job, checkpoint):
        approved, spec = self.approved, job["spec"]
        if (self.used or job["id"] != self.job_id or job.get("worker") != approved["worker"]
                or job.get("request_key") != approved["request_key"]
                or spec.get("capability") != "code.prepare" or spec.get("project") != approved["project"]
                or spec.get("task_id") != approved["task_id"] or spec.get("prepare_digest") != self.digest):
            raise Refused("job does not match exact owner-approved manifest")
        self.used = True
        project = self.projects[approved["project"]]
        raw_sources, originals = {}, {}
        for name, digest in approved["files"].items():
            checkpoint()
            raw = self._read(project.root, name, checkpoint)
            if sha(raw) != digest:
                raise Refused("approved source changed")
            try:
                originals[name] = raw.decode("utf-8")
            except UnicodeError:
                raise Refused("only UTF-8 source is supported") from None
            raw_sources[name] = raw
        self.verifier(self.git, project.root, approved["base_commit"], raw_sources, checkpoint)
        payload = canonical({"task": approved["instructions"], "base_commit": approved["base_commit"],
                             "files": [{"file": k, "source": v} for k, v in originals.items()]})
        if len(payload) > MAX_INPUT:
            raise Refused("preparation input too large")
        checkpoint()
        self._reserve(job)
        checkpoint()
        try:
            result = self.runner(self.binary, self.budget, payload, checkpoint)
            checkpoint()
            changed, cost = replacements(result, originals, self.budget)
            diffs = {}
            for name, source in changed.items():
                diffs[name] = "".join(difflib.unified_diff(originals[name].splitlines(keepends=True),
                                      source.splitlines(keepends=True), fromfile="a/" + name, tofile="b/" + name))
            # The bundle contains complete replacements and a human review diff.
            # No generated code is executed, imported or applied to the repository.
            bundle = canonical({"version": 1, "job": job["id"], "fence": job["fence"],
                                "manifest": self.digest, "base_commit": approved["base_commit"],
                                "original_sha256": approved["files"], "replacements": changed,
                                "review_diffs": diffs, "estimated_cost_usd": cost,
                                "validation": "Python AST syntax only; tests not run"})
            if len(bundle) > MAX_OUTPUT:
                raise Halt("patch bundle too large")
            digest = sha(bundle)
            fd, name = tempfile.mkstemp(prefix=".prepare-", dir=self.artifacts)
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(bundle)
                    out.flush()
                    os.fsync(out.fileno())
                checkpoint()
                os.replace(name, self.artifacts / (digest + ".json"))
            finally:
                if os.path.exists(name):
                    os.unlink(name)
            checkpoint()
            return "completed", "sha256:" + digest
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
            raise Halt("preparation outcome uncertain; do not retry") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print the SHA256 of a locally reviewed W5c manifest")
    parser.add_argument("manifest")
    args = parser.parse_args(argv)
    try:
        print(manifest_digest(load_manifest(args.manifest)))
        return 0
    except (OSError, ValueError, TypeError, KeyError):
        print("Invalid preparation manifest.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
