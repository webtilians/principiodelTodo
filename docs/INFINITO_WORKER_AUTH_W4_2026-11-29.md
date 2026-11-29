# INFINITO Workers — W4 authenticated communication pilot

Builds on merged PR #213 (W1–W3). This is a server protocol, not an installed worker service or a commercial multi-user deployment. It is disabled unless INFINITO_WORKERS_ENABLED=1 and the configured public issuer uses HTTPS. No configuration, daemon, subscription, provider spend or worker execution is enabled by merging.

## Identity and storage

- Owner controls use the password-authenticated portal session (cookie scoped to /memory) and a CSRF token on every POST. An ordinary assistant or worker token cannot approve, enroll, verify, reconcile or cancel.
- Worker credentials are random opaque grants of kind worker-v1, valid for 30 days. The server binds identity to account and generated worker ID; request bodies cannot override them. They are returned once when enrolled. A worker can only claim, heartbeat and report. A worker credential is not a memory OAuth access token and is rejected on /mcp. Its grant wraps a domain-separated orchestration key, not the account memory key. Revoke first in the registry, then remove its grants. Re-enrollment uses a new worker ID, not a refreshed credential for an existing ID.
- Signed-in memory apps with the existing task_propose permission may call the optional worker_propose MCP tool; no worker credentials or owner authority are returned. Requests are inert until the owner approves the immutable spec. The optional task_id is a reference, not proof of approval or authorization.
- Per-account workers.sealed snapshot uses the account-derived orchestration key and authenticated account label. SQLite runs in memory, reusing the W1–W3 transition model. Each write holds an OS file lock and atomically replaces the encrypted snapshot. No unencrypted database or job payload is written to disk. The W1–W3 plaintext test repository is not migrated.
- The pilot assumes a single server filesystem that supports reliable locking and atomic rename. Not a distributed database. Snapshot rebuild cost, rate limiting, account deletion concurrency and crash/load behavior must be tested before production rollout. Bounded storage (128 worker IDs, 1000 jobs, 10000 history entries and 16 MiB snapshot) fails closed; no automatic pruning of idempotency keys. A retention policy is still needed.
- Keep IDs opaque and never put secrets in them. No arbitrary commands, paths, URL fetches or free-form executable payloads. Project IDs must be mapped to an allowlisted worktree by the eventual executor. The capability set and project set are an explicitly allowed Cartesian product.

## Protocol

All JSON requests are bounded to 8192 bytes, strict fields, no-store responses. Owner endpoint GET /memory/workers/v1 (existing portal cookie) returns workers, jobs and csrf. POST to that endpoint with the same cookie, Content-Type: application/json and X-INFINITO-CSRF header.

Owner actions (JSON examples):

    {"action":"enroll","capabilities":["code.prepare","code.test"],"projects":["infinito"]}
    {"action":"propose","request_key":"demo-1","capability":"code.prepare","project":"infinito"}
    {"action":"approve","job":"<job-id>"}
    {"action":"verify","job":"<job-id>","accepted":true}
    {"action":"history","job":"<job-id>"}
    {"action":"cancel","job":"<job-id>"}
    {"action":"reconcile","job":"<job-id>","completed":false}
    {"action":"revoke","worker":"<worker-id>"}

Enrollment returns the worker ID, token and expiry seconds. Do not log or save the token in INFINITO memory. The future worker must store it in OS credential storage (DPAPI/Keychain or a dedicated cloud secret store). There is no token refresh in this pilot; revoke and enroll again. Worker API POST /api/workers/v1 uses Authorization: Bearer <worker-token> and JSON:

    {"action":"claim","lease_seconds":30}
    {"action":"heartbeat","job":"<job-id>","fence":1,"lease_seconds":30}
    {"action":"report","job":"<job-id>","fence":1,"outcome":"completed","artifact":"commit-abc"}

Claim returns job:null if no eligible job. Idle clients should poll no more frequently than every 10 seconds, use exponential backoff on outages and stop on revoked/expired credentials. Honor the returned lease and fence; an expired lease means uncertainty, never permission to repeat an external effect. Report is not verification. The worker must independently observe its subprocess and the verifier must inspect actual artifacts. Client must not continue side effects if revoked or disconnected. This protocol fences server transitions, not external side effects.

Schedule is a one-shot UTC not_before; after uses independently verified dependencies; supervisor only proposes. There is no recurring scheduling, autonomous approval, model execution, budgeting, external device control or real worker process here. A future authenticated client may be local or hosted; server does not depend on client OS.

## Before enabling a pilot

Run tests/test_remote_workers_v3.py with server dependencies and tests/test_worker_orchestrator_v3.py. Use a disposable account and synthetic tasks; perform independent review of auth, grant revocation, rate limiting, TLS and CSRF, filesystem locking, failures after writes, retention and restore. Worker grants are excluded from existing backups; workers.sealed is deliberately not in the current backup allowlist. Restoring must not be treated as permission to replay work. A durable retention and backup/reconciliation policy is required before real tasks. Do not expose the feature flag in production yet.

## W5 handoff (Claude Code and Desktop)

Add an explicit owner UI for registration, approvals and revocation, and a worker client with secure local credential storage, bounded polling/backoff and real cancellation. Map project identifiers to user-selected directories, invoke only vetted agent operations inside isolated worktrees, prohibit arbitrary shell strings, automatic merge/deploy and unapproved spending. Use approved task instructions only after binding to the immutable execution request; preserve the existing human task queue. Return a real commit/diff/test artifact, then independently verify. Test network loss, cancellation, device shutdown, expired token, duplicate report, account isolation, no unauthorized action/cost and restart. Start with a deterministic read-only test worker, then one approved code-prepare job in a disposable repository. No GPU server purchase needed.

## Concurrency, crash and load tests (P4)

`tests/test_remote_workers_load_v3.py` needs the server dependencies. It runs in the Linux `server` CI job, and was run on Windows 11 with Python 3.11. It covers the requirements listed under "Identity and storage":

- **Simultaneous claims.** Four threads and four separate processes (spawn) claim one approved job at the same moment. Exactly one wins, with fence 1 and a single `claimed` history entry. A loser cannot heartbeat the job, a stale fence is refused, and an expired lease becomes `uncertain` that nobody can claim again.
- **A writer killed (`os._exit`) while saving.** It dies while writing the temporary snapshot, after writing it but before the rename, or right after the rename. The repository opens in the old state in the first two cases and in the new state in the third, never broken. A truncated snapshot fails authentication and is never half read.
- **Rebuild cost at the limits.** 128 workers, 1000 jobs with the largest specs and 10000 history rows, and the same rows padded to just under 16 MiB.
- **Races.** An account deleted while a claim holds the lock, and a revocation racing a heartbeat in both orders. Revocation and execution transitions are serialized by the lock: a heartbeat that got in first renews the lease once; one that comes after is refused, and the job is `uncertain`.

Fixes in `remote_workers_store.py` (the tests fail without them):

1. A crashed writer left its temporary `.workers-*` file (sealed, up to 16 MiB) in the account folder for good. Each transaction now removes such files under the lock, where no live writer can be between `mkstemp` and the rename.
2. On Windows the open lock file cannot be deleted, so `rmtree` left the account folder behind. A claim in progress then wrote `workers.sealed` back into the folder of a deleted account and answered 200. Now `_save` checks, under the lock, that the snapshot on disk is the one the transaction read (inode, size, mtime) and that the lock file still exists. If not, it writes nothing and the request gets 503. On Linux `rmtree` removes the folder, so that write should already have failed; not checked without the fix. The new check also covers a first write there.

Measured times in seconds, from single runs (not a benchmark; the test prints them as `P4 timings` in every run). Every operation restores and re-encrypts the whole snapshot, so the cost grows with its size:

| Where | Snapshot | overview | idle claim | refused propose at 1000 jobs | one write |
| --- | --- | --- | --- | --- | --- |
| Windows 11, local | 3.9 MiB (row limits) | 0.11 | 0.23 | 0.14 | — |
| Windows 11, local | 15.9 MiB (byte limit) | 0.41 | — | — | 0.55 |
| Linux, `server` CI job (GitHub ubuntu-latest, run 46320015991) | 3.9 MiB (row limits) | 0.07 | 0.12 | 0.14 | — |
| Linux, `server` CI job (same run) | 15.9 MiB (byte limit) | 0.12 | — | — | 0.29 |

Still open, for the independent review (P5):

- Windows only: `msvcrt.locking` gives up after about 10 s, so a transaction that waits longer than that for the lock gets 503 (it fails closed). With sub-second transactions this did not happen in the tests. Production runs on Linux, where `flock` waits.
- A request whose credential was checked just before its account was deleted can still recreate the account folder. The store creates it lazily, like the other per-account stores. It can then write a new repository there, sealed with the deleted account's key. A later account with the same name would get 503 from workers until that file is removed. The window is the time between the credential check and the store opening. This affects how all per-account stores are created, not only workers, so it is left for P5 rather than changed here.
