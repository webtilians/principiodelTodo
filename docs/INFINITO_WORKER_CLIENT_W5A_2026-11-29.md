# INFINITO Workers W5a — first real protocol client

W4 #214 is merged. W5a implements a portable foreground polling client and a deterministic, read-only Python review adapter. It is not a Claude Code runner, installed Desktop service, or a production-ready worker. No subprocess, LLM call, source upload, project modification or model spend occurs. The review only checks Python syntax and hashes explicitly selected files; it is not a comprehensive security review or test suite.

## Pilot configuration (local owner only)

Create a local JSON file outside the worktree, with no token:
```json
{
  "issuer": "https://example.test",
  "worker": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "projects": {
    "infinito": {
      "root": "/absolute/path/to/disposable/project",
      "files": ["sample.py"]
    }
  },
  "artifacts": "/absolute/path/to/private/review-artifacts"
}
```
Use the actual trusted HTTPS origin and the worker ID from W4 owner enrollment. The owner must grant only code.review and the configured project. Do not enroll a broad capability set for this client. Use a disposable project and private artifact directory on a local filesystem, not an adversarial shared filesystem. The paths are locally approved, never supplied by a server job. At most 20 files, each <=256 KiB; no symlink traversal, no special files. A local malicious filesystem writer could race path checks; this is not an OS sandbox. The local artifacts contain relative names and hashes, not source code. Protect them using OS permissions; Windows ACLs and artifact retention need Desktop integration.

Install the package in a test environment and run `python -m infinito3.worker_client CONFIG.json --once`; remove --once for a foreground polling loop. The credential is entered via a non-echoing prompt, held in memory only, never in configuration/argv/logs. No credential persistence, unattended startup or enrollment UI here. W4 remains off by default; do not enable on production until the separate security, backup/reconciliation and rate-limit review is complete.

## Protocol and failure semantics

The client uses W4's worker-only POST endpoint, validates TLS using the system trust store, disables proxy inheritance and redirects, bounds response size, and uses a short socket timeout (not a hard wall-clock deadline against a stalled peer). It accepts only an expected worker ID, running job, opaque UUID, fence and known spec fields. Local adapter enforces capability/project independently. Initial lease is derived from server claim timestamps; heartbeat returns lease_until and server_now so renewal does not assume synchronized client wall time. Monotonic local deadlines conservatively subtract request transit and a one-second margin. The client rechecks the lease before work, at bounded file-read checkpoints, and before reporting. Revocation, cancellation, stale lease or heartbeat failure stops work at a checkpoint. This is cooperative cancellation; it cannot guarantee instant interruption of blocking file I/O or parsing. Never reuse this mechanism as the only safeguard for an external side effect.

Idle successful polls are spaced ten seconds apart. An ambiguous claim or heartbeat is fail-stop, not automatically retried. Only the exact same report can be retried after a lost acknowledgement, at most three attempts; no re-execution. If a report or claim outcome is uncertain, the owner inspects and reconciles it. The server prevents automatic replay of uncertain jobs. After restart check the owner queue before starting a new client; no durable client outbox or auto-recovery yet. Do not restore a stale server snapshot or duplicate credentials across executors. A production launcher must enforce single instance, secure credential storage and explicit restart policy.

The artifact is a local JSON file named by SHA256; server receives only the digest reference and outcome. Worker-reported completion remains review until the owner independently verifies. A syntax error is reported as failed, not fixed automatically.

## Verification and handoff

Run `python -m pytest tests/test_worker_client_v3.py tests/test_remote_workers_v3.py tests/test_worker_orchestrator_v3.py -q` with server extras for authenticated ASGI tests. Tests use synthetic data, actual local files, an in-process orchestration store, and the real W4 authenticated ASGI route for an end-to-end case. No network inference, actual Claude execution or production deployment.

W5b (Claude on the PC): implement owner UI, secure credential store and enrollment, Desktop single-instance service, reliable stop/pause/cancellation, safe restart and backoff for definitely non-committed requests, durable result outbox, allowlisted worktree operations, verified budget and agent permissions. Test with an isolated repo and a deterministic read-only job; then integrate Claude Code's supported noninteractive interface with independently observed process exit/artifacts, sandboxed filesystem/network, scoped credentials and no auto-merge/deploy. Validate real revocation, timeout and process-tree termination before enabling a code-writing worker. Do not bypass confirmation or treat memory as authorization. W6 autonomous policies only after this works end to end.
