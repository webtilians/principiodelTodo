# INFINITO Workers — W4 authenticated communication pilot

Builds on merged PR #213 (W1–W3). This is a server protocol, not an installed worker service or a commercial multi-user deployment. It is disabled unless INFINITO_WORKERS_ENABLED=1, the configured public issuer uses HTTPS and INFINITO_WORKERS_ACCOUNTS names at least one account (P3, below). No configuration, daemon, subscription, provider spend or worker execution is enabled by merging.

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

## Allowed accounts (P3)

`INFINITO_WORKERS_ACCOUNTS` lists, separated by commas, the accounts that may use workers once `INFINITO_WORKERS_ENABLED=1` (compared in lower case; spaces and empty entries are ignored). Empty or unset means nobody: `remote_workers.enabled()` is then false, so the routes are not mounted and the MCP worker tools are not registered, exactly as with the flag off. On a server without the flag, merging this changes nothing.

With the flag on, for an account that is not on the list:

- the four routes (`/memory/workers/v1`, `/api/workers/v1`, `/memory/workers`, `/api/devices/v1/work`) answer `404 Not Found`, as if they did not exist, whenever the request carries a valid credential of that account (owner session, worker grant or device-worker grant), and `workers.sealed` is not opened. A request without a valid credential has no known account: it reaches the route and is refused as before (401, or the redirect to `/memory` on the page);
- `tools/list` does not show `worker_propose`, `worker_delegate` or `worker_recommend`, and calling one answers `Unknown tool: <name>`, as for a tool that does not exist (an MCP middleware in `remote.py`; each tool also checks the list itself). A private address (`/u/…/mcp`, no account) never sees them;
- the memory page has no link to workers today, so nothing else needs hiding.

The list is read on each request. Taking an account off it (and restarting the service, which is how a changed environment reaches it) stops its enrolled workers at their next call with 404, which the W5 client treats as a refusal and stops; their grants and repository stay untouched in case the account is put back.

This is one more defence. It does not replace the isolated HTTPS pilot deployment (W8, P6).

Tests: `tests/test_remote_workers_accounts_v3.py` (the list, the routes with valid credentials of every kind, taking an account off, the real router with the flag and list combinations, and the MCP tools listed and called over a loopback server).

## W5 handoff (Claude Code and Desktop)

Add an explicit owner UI for registration, approvals and revocation, and a worker client with secure local credential storage, bounded polling/backoff and real cancellation. Map project identifiers to user-selected directories, invoke only vetted agent operations inside isolated worktrees, prohibit arbitrary shell strings, automatic merge/deploy and unapproved spending. Use approved task instructions only after binding to the immutable execution request; preserve the existing human task queue. Return a real commit/diff/test artifact, then independently verify. Test network loss, cancellation, device shutdown, expired token, duplicate report, account isolation, no unauthorized action/cost and restart. Start with a deterministic read-only test worker, then one approved code-prepare job in a disposable repository. No GPU server purchase needed.
