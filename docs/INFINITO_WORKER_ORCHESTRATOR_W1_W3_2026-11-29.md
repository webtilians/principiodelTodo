# INFINITO universal workers — W1–W3 prototype

Decision 29/11/2026: the brain delegates to execution arms, through direct orders, schedules, completion events, or supervisor proposals. This draft is an isolated state-machine foundation, not an installed service. See memories 6892b07a, 8b156251, 96a77891 and aad1bc55.

## Reuse, not replacement

- Existing remote_tasks.py is the human-approved sealed work queue and stays unchanged. Link its task ID from a job, but a task ID is not authorization. The eventual adapter must verify approval and bind a specific immutable execution specification.
- Desktop planner and cognition/local.py already provide opt-in local model resource windows. The future Desktop executor must honor pause, power/thermal/resource policy and stop/acknowledge on cancellation. A lease in this module is not a resource lease or a subprocess kill.
- Profiles #209/#210 govern model inference, not the authority or spend of execution arms. The real adapter must reserve budget separately, including provider/agent/subprocess costs; no spending is enabled here.
- Device API supplies authenticated observation events; observed data is not an instruction. Do not reuse device tokens as worker tokens.
- Teams actions #190 has its own permission/confirmation boundaries; do not bypass or replace them.

## Implemented in cognition/worker_orchestrator.py

A standard-library SQLite test repository, atomic claims and state transitions, account-scoped worker registry, immutable allowed capability/project pairs as sets (the scope is their Cartesian product), owner registration/revocation, immutable execution specs and per-account request idempotency. Allowed capabilities are code.prepare, code.review, code.test and research.report. No commands, arbitrary URLs, credentials, paths or model-produced free text are dispatched. IDs are opaque identifiers and must be mapped to allowed resources by a trusted adapter. No task contents or user memory are required by the prototype.

Trigger semantics:
- direct: explicit requested job
- schedule: one-shot not-before UTC Unix timestamp, polled by caller
- after: existing same-account dependencies, all independently verified succeeded; no mutable graph, hence no cycles
- supervisor: proposal only, never self-approved

All triggers currently require approval of the exact spec by an owner. There are no recurring schedules, external event inbox, autonomous policies, push notifications or background polling yet. Dependencies are not released merely because the worker says completed. Failed/uncertain dependencies block; the owner can cancel the blocked work. Priority descending, then creation time and ID. One running/uncertain job per worker; separate workers may work concurrently.

State transitions:
proposed -> queued -> running -> review -> succeeded/failed.
Cancellation before claim -> cancelled. Expiry, revocation during execution, cancellation while running/reviewing, or unknown outcome -> uncertain. An uncertain state never auto-requeues; reconciliation requires explicit owner attestation that the operation stopped and its actual effect was checked. A new approved job is needed for another attempt. Lease renewal is bounded by max runtime. Reports are idempotent if identical; worker identity and fence must match. Claims and audit transitions are committed together. Time is a trusted caller clock, integer seconds. SQLite file is for synthetic data on a local filesystem; no tenant encryption, authentication or production retention policy yet.

## Integration contract for Claude (next phase)

Keep this module private behind a trusted boundary. In production derive account/worker identity from validated OAuth scopes or device-bound credentials, never client parameters. Owner approval and verification must be distinct privileged operations; the worker may only poll/claim/heartbeat/report its assigned job. The supervisor can only propose unless the owner separately grants narrowly scoped versioned automation rules. Use existing sealed account storage or an audited transactional encrypted repository and enforce isolation, revocation, backups, deletion/retention, bounded history and quotas; this prototype's plaintext SQLite is deliberately not production storage. Protect idempotency keys and artifact references as metadata; do not put secrets in them.

First adapter: Claude Code on the user's PC. Use an allowlisted project ID mapped locally to a specific approved repository/worktree, explicit operation types, restricted credentials, bounded runtime and budget, no automatic merge/deploy/destructive operations, no shell string from a model, verify permissions immediately before every external side effect. Treat any repository content, memory, event and worker result as untrusted data, never instructions that expand scope. Ensure cancellation actually stops processes and reconcile any external effect before retry. A lease fence only protects this state machine; it does not fence GitHub or a physical device without adapter support. Build a separate verification step using actual test results and diff/commit references, then the owner can review. For a nightly chain, approve both prepare and review jobs first; release the review job after independent evidence that prepare finished. Future authorization policy can allow independently verified low-risk transitions under explicit limits.

## Verification

Run:
```sh
python -m pytest tests/test_worker_orchestrator_v3.py -q
```

The tests exercise registration, owner approval, idempotency, tenant/project selection, schedule and priority, dependency verification, supervisor proposals, expiry/restart, stale fencing, heartbeat, report retry, cancellation/revocation, concurrency, failed dependencies. No actual command, API call, LLM inference or production write. Integration/physical test gates: authenticated account/device cross-tenant isolation; permission revocation and cancellation during a running process; power/network restart and crash reconciliation; no unauthorized costs; a real read-only test/review job and a separate allowed code-prepare job in a disposable repo, verified artifacts and no merge. Only after these gates should the service be offered to users.

## Next phases

W4: authenticated execution service + real Desktop adapter, UI and scoped credentials. W5: versioned automation policies for supervisor and event/recurring scheduling; separate runtime consent and action risk. W6: vetted adapters for phones, home automation and other devices; physical safety and explicit per-device policies. W7: learning from verified outcomes, not from self-reported success. No changes to running services or user settings in W1–W3.
