"""DEV only: separate exact W5c proposal evidence from final application."""

import hashlib
import json
import os
import subprocess

import pytest

from tests.test_worker_prepare_v3 import WORKER, adapter, world  # noqa: F401 (fixture)
from src.infinito3.worker_prepare import manifest_digest


def witness(raw, receipt, approved, root, git_blob, *, project, attempt, path):
    """Fixed fixture authority; output contains statuses, never the source."""
    if not receipt or receipt["state"] != "review":
        return False, None
    result, spec = receipt["result"], receipt["spec"]
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    if (result["outcome"], result["artifact"]) != ("completed", digest):
        return False, None
    if receipt["fence"] != attempt or spec["project"] != project:
        return False, None
    if approved["project"] != project or receipt["worker"] != approved["worker"]:
        return False, None
    bundle = json.loads(raw)
    if (bundle["job"], bundle["fence"]) != (receipt["id"], attempt):
        return False, None
    if bundle["manifest"] != spec["prepare_digest"] or bundle["manifest"] != manifest_digest(approved):
        return False, None
    if bundle["base_commit"] != approved["base_commit"] or bundle["original_sha256"] != approved["files"]:
        return False, None
    if path not in bundle["replacements"] or path not in approved["files"]:
        return False, None
    original = git_blob(root, approved["base_commit"], path)
    if hashlib.sha256(original).hexdigest() != approved["files"][path]:
        return False, None
    # Keep whole proposed bytes within this local verifier. No source is
    # exported to memory, and no content is run. Application remains unknown.
    return True, bundle["replacements"][path].encode("utf-8")


@pytest.mark.parametrize(
    "case,expected,bytes_only",
    [
        ("exact", (True, True, None), True),
        ("other-path", (False, False, None), True),
        ("different-raw-byte", (False, False, None), True),
        ("later-edit", (True, False, None), False),
        ("no-receipt", (False, False, None), True),
        ("wrong-attempt", (False, False, None), True),
        ("wrong-project", (False, False, None), True),
    ],
)
def test_proposal_witness_is_not_a_claim_of_application(world, case, expected, bytes_only):
    git, source, approved, base, engine, job = world
    outcome, reference = adapter(world).run(job, lambda: None)
    engine.report("alice", WORKER, job["id"], job["fence"], outcome=outcome, artifact=reference)
    receipt = engine.get("alice", job["id"])
    raw = (base.artifacts / (reference.split(":")[1] + ".json")).read_bytes()

    root = source.parent
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)

    def run(root, *args):
        return subprocess.check_output([str(git), "-C", str(root), *args], env=env)

    def blob(root, commit, path):
        return run(root, "show", f"{commit}:{path}")

    path = "other.py" if case == "other-path" else "main.py"
    final_source = b"def f():\n    return 3\n" if case == "later-edit" else b"def f():\n    return 2\n"
    (root / path).write_bytes(final_source)
    run(root, "add", "--", path)
    run(root, "commit", "-m", "synthetic final state")
    final_commit = run(root, "rev-parse", "HEAD").decode().strip()
    if case == "different-raw-byte":
        # One different byte in auxiliary metadata, proposal bytes unchanged.
        patched = raw.replace(b"Python AST syntax only", b"Python AST syntax Only", 1)
        assert len(raw) == len(patched) and sum(x != y for x, y in zip(raw, patched)) == 1
        raw = patched

    observed_blob = blob(root, final_commit, path)
    candidate_values = [value.encode("utf-8") for value in json.loads(raw)["replacements"].values()]
    assert (observed_blob in candidate_values) is bytes_only
    accepted, proposal = witness(
        raw, None if case == "no-receipt" else receipt, approved, root, blob,
        project="different" if case == "wrong-project" else "app",
        attempt=job["fence"] + (case == "wrong-attempt"), path=path,
    )
    application_actor = None
    assert (accepted, bool(accepted and proposal == observed_blob), application_actor) == expected
