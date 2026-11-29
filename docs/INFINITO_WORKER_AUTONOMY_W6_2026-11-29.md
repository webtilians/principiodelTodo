# W6 — Supervisor autonomy pilot

The owner can preauthorize narrowly scoped deterministic work. The first
autonomous capability is code.static_review: local syntax and hash inspection,
not Claude Code, code modification, test execution, shell access or a model
call. Existing manual code.prepare and code.review jobs retain their approval
requirements. A memory, model recommendation or task ID is not authority.

## Authorize a policy

W4 must remain disabled in production until its independent security,
retention/backup, rate-limit and real-device gates have passed. On an isolated
test server, open /memory/workers as owner, register a dedicated static worker
and configure its explicit local file allowlist in Desktop. The policy's
worker must have only code.static_review capability, and the named project.
Enter a unique policy ID and a JSON rule in the owner panel or submit the
authenticated owner API create_policy action. Example (replace IDs and times
with actual values; timestamps are UTC Unix seconds):

    {
      "worker": "REGISTERED_WORKER_ID",
      "project": "demo",
      "trigger": "schedule",
      "client": null,
      "parent": null,
      "starts": 1795950000,
      "expires": 1795953600,
      "interval": 600,
      "max_runs": 3
    }

Rules are immutable versions; use a new ID only after revoking the previous
one. The owner grants at most seven days, thirty dispatches per rule, at least
sixty seconds between dispatches. Rule approval is separate from worker
enrollment and from the existing per-job approval. The server does not infer
consent from instructions. The local worker's file allowlist remains an
independent boundary.

Triggers:
- schedule: due when a dedicated worker polls. Missed intervals coalesce into
  one run, not a replay of every missed slot.
- after: set parent to a same-account, same-project job ID, max_runs to 1.
  Only independently verified succeeded parents qualify, not self-reported
  completion or failure. No dependency graph mutation.
- supervisor: set client to the exact authenticated OAuth client ID (not the
  display name), parent to null. The worker_delegate MCP tool uses the calling
  application's server-authenticated identity, requires task_propose
  permission and an existing matching owner rule. The caller supplies only
  policy_id and a stable event_key. It cannot choose the action, worker,
  project, quota or schedule. Retrying an already accepted event returns
  the same job ID, not another execution.

This is the dispatch interface for the supervisor, not yet integration into
the cognitive engine's autonomous reasoning cycle. There is no daemon that
runs disconnected workers or calls paid models. A registered Desktop static
worker needs to be running to execute the review. Dates are UTC seconds and
intervals elapsed seconds, not a local-time/DST cron schedule.

## Lifecycle

Policy and job writes share the existing transaction and sealed repository.
Legacy snapshots without a policies table restore with an empty table.
Dispatches have stable reserved request keys, rule IDs, assigned worker and
audit events. At most one unfinished job per rule; a review awaiting owner
verification blocks further dispatch. The count is dispatches, not successes.
Jobs remain separately reviewable. Rule expiry/revocation prevents new claims
and renewals: queued jobs cancel; running jobs become uncertain and need owner
reconciliation. Revoking a worker also revokes its active rules. An already
produced result is retained for human verification, not automatically accepted.

The pilot assumes a trusted local static adapter. Credentials authenticate
worker identity, not the integrity of the remote machine or implementation.
The protocol does not guarantee physical cancellation of an already running
operation. No model cost is authorized; server/PC resource consumption still
exists. There are no automatic code writes, paid inference, deployment,
external device operations or arbitrary external event sources. Policy
creation is an owner-only password-session/CSRF action; no MCP or worker tool
can authorize rules. A disconnect/reconnect of an OAuth app with the same
client ID does not itself revoke a rule; revoke that rule explicitly too.

## Validation

Run tests/test_worker_policies_v3.py and tests/test_remote_workers_v3.py with
pytest, plus W1–W5 regression tests. Tests cover dispatch limits, scope,
independent verification, expiry, revocation, idempotency, concurrency,
authenticated owner forms and sealed persistence. No model calls or production
activation. Before wider use, independently test real Desktop cancellation,
policy and credential revocation, load, backup/restore reconciliation, actual
MCP caller binding and end-to-end cognitive engine integration. W7 should
evaluate verified results, not treat a worker's claim as evidence of success.
