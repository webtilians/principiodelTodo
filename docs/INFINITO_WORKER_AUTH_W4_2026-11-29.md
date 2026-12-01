# INFINITO Workers — W4 authenticated communication pilot

Builds on merged PR #213 (W1–W3). This is a server protocol, not an installed worker service or a commercial multi-user deployment. It is disabled unless INFINITO_WORKERS_ENABLED=1, the configured public issuer uses HTTPS and INFINITO_WORKERS_ACCOUNTS names at least one account (P3, below). No configuration, daemon, subscription, provider spend or worker execution is enabled by merging.

## Identity and storage

- Owner controls use the password-authenticated portal session (cookie scoped to /memory) and a CSRF token on every POST. An ordinary assistant or worker token cannot approve, enroll, verify, reconcile or cancel.
- Worker credentials are random opaque grants of kind worker-v1, valid for 30 days. The server binds identity to account and generated worker ID; request bodies cannot override them. They are returned once when enrolled. A worker can only claim, heartbeat and report. A worker credential is not a memory OAuth access token and is rejected on /mcp. Its grant wraps a domain-separated orchestration key, not the account memory key. Revoke first in the registry, then remove its grants. Re-enrollment uses a new worker ID, not a refreshed credential for an existing ID.
- Signed-in memory apps with the existing task_propose permission may call the optional worker_propose MCP tool; no worker credentials or owner authority are returned. Requests are inert until the owner approves the immutable spec. The optional task_id is a reference, not proof of approval or authorization.
- Per-account workers.sealed snapshot uses the account-derived orchestration key and authenticated account label. SQLite runs in memory, reusing the W1–W3 transition model. Each write holds an OS file lock and atomically replaces the encrypted snapshot. No unencrypted database or job payload is written to disk. The W1–W3 plaintext test repository is not migrated.
- The pilot assumes a single server filesystem that supports reliable locking and atomic rename. Not a distributed database. Snapshot rebuild cost, rate limiting, account deletion concurrency and crash/load behavior must be tested before production rollout. Bounded storage (128 worker IDs, 1000 jobs, 10000 history entries and 16 MiB snapshot) fails closed; finished jobs and their idempotency keys are pruned after the retention window (P2, below).
- Keep IDs opaque and never put secrets in them. No arbitrary commands, paths, URL fetches or free-form executable payloads. Project IDs must be mapped to an allowlisted worktree by the eventual executor. The capability set and project set are an explicitly allowed Cartesian product.

## Retention, backups and restore (P2)

**Retention.** Before each operation the repository prunes, in one atomic transaction saved on its own (so a refused operation does not undo it), the finished jobs (`succeeded`, `failed`, `cancelled`) whose last change is older than `RETENTION_DAYS` (proposed: 120 days; decision for the owner in the P2 pull request), together with their history, their feedback and their idempotency key. The cutoff moves once per UTC day, so pruning happens at most once a day. It never prunes what still waits for someone (`proposed`, `queued`, `running`, `review`, `uncertain`), a dependency of a job that stays, the parent of any policy, or the jobs of a policy that is still active (their `auto:` key is what stops that policy from repeating them; such jobs go the day after the policy expires). Each pruning is recorded in the history under the pseudo-job `maintenance` (counts and cutoff, no identifiers) and the last 20 records appear in the owner overview as `maintenance`, with `retention_days`. Those records are pruned with the same window.

Why 120 days: longer than the 90-day learning window (W7), so no verified evidence is lost, and long enough that a client retrying a request key months later is not expected. After the window, a retried `request_key` creates a new proposal, which again needs the owner's approval: it is never executed by itself. With far more than ~8 finished jobs a day the 1000-job limit is still reached before 120 days and the repository fails closed as before; a shorter window or a larger limit would then be needed.

**Backups (proposal implemented; decision for the owner).** `workers.sealed` is now in `PERSON_FILES` and `MEMBER` (`remote_backup.py`); a copy refuses one that does not start with `WKR1`. A restore leaves `workers.restored` (a random value, no secret) next to each restored repository, and the first time the repository opens it is quarantined:

- every worker is revoked in the registry; their grants were in `grants.db`, which a copy never holds, so every old token is refused anyway. Workers must be enrolled again with new IDs;
- every active policy is revoked;
- every unfinished job (`proposed`, `queued`, `running`, `review`, `uncertain`) becomes `uncertain` with reason `restored_from_backup`, which only the owner closes with `reconcile` after checking what really happened. Until then nothing can be claimed, not even by a worker enrolled after the restore. The old request keys still return the old jobs, so restoring never reopens work.

The quarantine is recorded under `maintenance` with a hash of the marker, so if the server stops between saving it and removing the marker it is not applied twice. Finished jobs, history and feedback come back as they were.

The alternative is to leave `workers.sealed` out of the copies (revert the two `remote_backup.py` lines and the restore marker). Then a restore loses every worker registration, job, history, policy and feedback of every account: owners enrol workers again and repropose; any work that was running at the time is not visible to reconcile. Retention and the deletion test stay either way.

**Account deletion.** `infinito-remote remove` deletes the account folder (`remote_accounts.py`, `rmtree`) with `workers.sealed` in it, also while a job is claimed, and then drops the account's grants. Tested: the worker's next heartbeat or claim is refused with 401 and does not recreate the folder.

Seen in passing and out of scope: `devices.sealed` and `track*.sealed` are not in the copies either (documented in `remote/README.md` for devices); unchanged.

Tests: `tests/test_remote_workers_retention_v3.py` (pruning with a fake clock, dependencies and policy parents, atomic failure, quarantine applied once, a backup and restore round trip through the real routes, an unsealed copy refused, account deletion with an active claim).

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

## Rate limits (P1)

One `remote_workers.Limits` per server process (built once in `remote.build_app`, like `remote_devices.Pace`) is shared by `POST /api/workers/v1`, `POST /api/devices/v1/work`, `GET/POST /memory/workers/v1`, the `/memory/workers` portal page and the MCP tools `worker_propose`, `worker_delegate` and `worker_recommend`, so a second way in is not a second allowance. It reuses `remote_devices.Throttle` (sliding hour, thread-safe, in process memory): a restart starts every count again, and with more than one server process each would count on its own (the pilot runs one).

Every refusal happens before `workers.sealed` is opened or written. HTTP routes answer `429 {"error":"rate_limited"}` with `Retry-After` (seconds until a call fits again); the portal page answers a short 429 page; the MCP tools answer `Not now: …` and record nothing.

| Bucket | Key | Proposed allowance per hour | Counts |
| --- | --- | --- | --- |
| worker | account + worker ID | 1,800 | worker and device-worker calls (claim, heartbeat, report) |
| owner | account | 600 | owner JSON API, portal page loads and form posts, MCP worker tools |
| account | account | 7,200 | everything above for that account |
| failures | client address (IPv6 /64 as one) | 30 | failed worker grants, owner sessions and device bindings |

The narrower bucket is checked first, so a worker over its own allowance does not spend its account's and cannot crowd out the account's other workers. After 30 failed credentials in an hour, nothing more from that address is checked, a valid credential included, until the oldest failure is an hour old. Client addresses come from `remote_accounts.client_address` (Caddy on the same machine passes the real address; uvicorn trusts only that). At most 10,000 addresses are remembered; past that the least recent are forgotten first, so a distributed attacker cannot exhaust memory, and such an attack has to be stopped upstream (Caddy or the firewall). Worker grants are 256-bit random tokens, so the failure limit bounds load rather than making guessing feasible.

Why these numbers (decision for the owner in the P1 pull request):

- The W5 client (`worker_client.py`, used by Desktop and the portable CLI) claims every 10 s when idle (360 an hour) and renews its lease every 5 s while it runs a job (720 an hour). A 429 on a heartbeat makes it stop the job and the job becomes uncertain, so 1,800 leaves 2.5× the busiest legitimate rate. `tests/test_remote_workers_limits_v3.py` replays a full day at that cadence (including a 4-hour job) with no refusal.
- 7,200 per account fits nine workers renewing leases at once (6,480) or four of them plus the owner's page every 10 s (tested). An account with more simultaneously busy workers needs a larger allowance.
- 600 owner calls is one every 6 s on average: a person on the page and an assistant proposing jobs.
- 30 failures per address: a client with a revoked credential stops at its first 401 (W5a), so repeated failures come from a misconfiguration or an attack.

The counters cost O(calls in the hour) per request for that key (at most 7,200 floats per account), acceptable for the pilot; a production rollout with many accounts should move to a bucketed counter.

Tests: `tests/test_remote_workers_limits_v3.py` (with the server dependencies). The limits are implemented; they still need the independent review below before a pilot.

## Before enabling a pilot

Run tests/test_remote_workers_v3.py with server dependencies and tests/test_worker_orchestrator_v3.py. Use a disposable account and synthetic tasks; perform independent review of auth, grant revocation, rate limiting, TLS and CSRF, filesystem locking, failures after writes, retention and restore. Worker grants are excluded from backups. workers.sealed is in the copies and quarantined on restore (P2, above), so restoring is never permission to replay work; the retention window and the backup option are the owner's decision before real tasks. Do not expose the feature flag in production yet.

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
