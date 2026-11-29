# W5c — programming worker, immutable preparation manifest and patch bundle

This pilot extends W5a/W5b in PR #215. The worker generates candidate changes to existing Python files via Claude Code and writes a local inert JSON bundle with full replacements and human-readable diffs. It does not alter the original repository, apply patches, run generated code, run project tests, commit, push, merge or deploy. It is deliberately not an unattended write-enabled agent. The permanent Desktop worker remains deterministic and no-cost.

## Exact approval

1. Register a separate programming worker (code.prepare only, one authorized project) at /memory/workers on an isolated HTTPS test server where W4 has passed its operational/security gates. Keep the credential private.
2. Prepare the usual W5 local config JSON with the worker ID, exact project root, selected files and private artifact directory outside the repository. Use a trusted local, fully materialized Git repository with no concurrent untrusted writers. Git executable must be an absolute native binary path.
3. Create and inspect a local manifest JSON (example below, fill real IDs, commit, hashes and task instructions). The owner explicitly approves the exact instructions, local file set and selected estimated cost cap before using it. The server stores the manifest hash, not the instruction text. Do not put secrets in source or instructions. The optional task_id reference is not itself proof that an existing task queue entry was approved; the manifest approval is the explicit authorization for this preparation.
4. Run `python -m infinito3.worker_prepare MANIFEST.json` to compute its canonical SHA-256. Propose a job using the worker_propose MCP tool or owner JSON API: capability=code.prepare, project and request_key from manifest, task_id, prepare_digest=the exact printed SHA-256. In the owner panel compare the displayed digest against your reviewed manifest and approve this exact job. Use the returned job ID for the client. Legacy code.prepare jobs without a digest cannot invoke this adapter.
5. Run a one-shot client using explicit consent:

```
python -m infinito3.worker_client CONFIG.json --once --claude-exe ABSOLUTE_CLAUDE_EXE --git-exe ABSOLUTE_GIT_EXE --prepare-manifest MANIFEST.json --job-id APPROVED_JOB_ID --budget-usd 0.20 --allow-source-upload
```

The CLI budget must equal manifest budget_cents / 100. The example amount is illustrative, not an authorization to spend. The installed Claude CLI's own account, settings, managed policies and provider apply. No real calls have been performed. See W5b for limitations of the CLI flags, cost estimates, login and process termination.

Manifest example (replace illustrative values):
```json
{
  "version": 1,
  "worker": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "project": "demo",
  "request_key": "prepare-demo-1",
  "task_id": "task-1",
  "base_commit": "1111111111111111111111111111111111111111",
  "instructions": "Change the function to return two; preserve its interface.",
  "files": {
    "main.py": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  },
  "budget_cents": 20
}
```

## Execution contract

The job claim is targeted to the approved ID. The worker validates account-bound worker identity, exact job/request/project/task/digest and lease, and verifies the local file SHA-256 hashes. Fixed read-only Git commands verify the repo root, HEAD and exact selected file blobs at the approved commit, with optional locks disabled and network protocols disallowed. This is a trusted local repository, not a filesystem sandbox. Dirty selected files or a different HEAD refuse execution. Files must match the raw Git blobs (CRLF/filter-converted copies can be refused). No path from remote instructions is opened.

Before the single inference call the client atomically creates and flushes a durable reservation keyed by the manifest hash in its private artifacts folder. A restart with the same manifest/folder cannot retry that call, even if the provider failed or a response was lost. Do not delete the marker or use a different folder to bypass it. This is a local one-shot spend reservation, not a centralized monthly budget, hard provider billing limit, or protection against the owner deliberately duplicating configurations.

Claude receives only the explicitly approved instructions and selected source, with tools disabled and fixed preparation prompt. The returned structured replacements must be unique, existing allowlisted Python files, within input/output bounds and syntactically parseable. No arbitrary patch application, new/deleted files or commands. The local bundle records base commit, original hashes, manifest hash, job/fence, full replacements, display diffs and estimated USD cost. The SHA-256 reference is returned to INFINITO; a person must inspect the actual local artifact independently before accepting its result. The display diff is not guaranteed directly applicable (e.g. missing trailing newlines); the complete replacement text is authoritative. Syntax validation is not semantic correctness or security validation. No generated code runs.

A failed claim, revoked lease, ambiguous inference or invalid output halts or refuses; no inference retries. The existing identical-report retry remains allowed. The local reservation and W4 queue require reconciliation after uncertainty. Any manual application of a candidate requires fresh review and tests in a separately isolated environment.

## Tests and remaining work

`python -m pytest tests/test_worker_prepare_v3.py tests/test_worker_client_v3.py tests/test_worker_claude_v3.py tests/test_remote_workers_v3.py -q`

The tests create disposable local Git repos and simulate model calls, verify manifest mutation and base mismatch refusal, targeted claims, output allowlists and syntax, artifact integrity and persistent no-replay reservations. Windows CI includes the preparation tests. Production still needs the W4 security/retention/rate-limit/backup review, real Desktop and Claude installation trials, secure multi-worker scheduling and centralized budget accounting, independent verification and actual isolated worktree/test execution before any write-enabled programming service or autonomous supervisor (W6). No infrastructure, API or subscription changes are made by the PR.
