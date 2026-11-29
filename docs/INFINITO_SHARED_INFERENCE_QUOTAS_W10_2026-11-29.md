# W10 — Shared inference entitlements and durable capacity accounting

W10 builds on W9's single-lane local model gateway. It adds operator-managed
service plans, per-account and aggregate admission limits, conservative
durable reservations and account-only usage reports. It is not a payment
processor, subscription checkout, provider invoice, or actual measured GPU
capacity. No money is charged and no third-party provider is called.

## Configuration

The existing W9 config now needs an explicit quotas section to launch the
HTTP service. Older model/account configuration remains readable by the
library for regression tests, but the executable refuses to start without
quotas. For illustration only, add the following section alongside models
and accounts (names must match your own W9 config):

```json
{
  "quotas": {
    "plans": {
      "pilot": {
        "minute_requests": 2,
        "daily_requests": 30,
        "monthly_input_bytes": 10000000,
        "monthly_output_tokens": 200000,
        "monthly_budget_micros": 5000000
      }
    },
    "assignments": {"pilot-a": "pilot"},
    "global": {
      "minute_requests": 10,
      "daily_requests": 500,
      "monthly_input_bytes": 100000000,
      "monthly_output_tokens": 2000000,
      "monthly_budget_micros": 50000000
    },
    "estimates": {
      "observer-small": {
        "input_micros_per_kib": 100,
        "output_micros_per_1000_tokens": 1000
      }
    }
  }
}
```

Values are hypothetical, not recommended prices or measured throughput.
All limits are integers; zero disables the relevant allowance (a zero
monetary limit still permits operations whose configured estimate is zero).
Every account has exactly one explicit plan, and every allowed model has
explicit rates. The global limits apply across all accounts, irrespective
of their plan. The operator can change assignments and caps on controlled
restart; earlier reservations still count against the new limits. Keep the
same stable account IDs and state directory. No user-supplied plan or budget
overrides exist. Credential provisioning remains the offline W9 procedure.

Units:
- rolling minute requests: dispatch reservations during the last 60 seconds;
- daily requests: UTC calendar day;
- monthly input: UTF-8 bytes of supplied message content, not token count;
- monthly output: requested output-token ceiling, not the eventual output;
- monthly estimated budget: integer millionths of one euro, computed from
  input KiB and requested output tokens using the configured rates, with each
  fractional component rounded upward. A million micros represents EUR 1.

Estimates are not upper bounds on electricity, hardware, service operating
cost, or actual charges. The operator must set allowances using real
measurements. A valid backend's reported input/output tokens are tracked
separately and are not independently measured.

## Atomic dispatch and recovery

After reaching the head of W9's FIFO queue, the gateway creates the durable
in-flight marker and reserves the request in SQLite before sending anything
to the backend. One BEGIN IMMEDIATE transaction checks both account and global
allowances and commits the reservation. A definite quota rejection returns
429 without inference or consuming a reservation; it releases the marker
and allows the next tenant to proceed. Queue timeouts also consume nothing.
Concurrent transactions cannot spend the same remaining allowance.

All admitted dispatches consume the full request count, input bytes,
requested output ceiling and estimated cost, even if the actual output
is shorter or an inference fails. Completion records validated backend
usage separately. A malformed response, timeout or uncertain ledger failure
blocks the lane. Unresolved reservations also block service restart even
if the marker was lost. The conservative scheme intentionally does not
refund unused output or ambiguous work. It is capacity accounting rather
than token billing. An HTTP response lost after settlement is not deduplicated;
clients must not automatically replay ambiguous requests.

The private state directory contains inference-usage.sqlite3 with account
IDs, model aliases, timestamps, quantities and status, not prompts, results,
credentials or memory keys. The database is restricted local metadata, not
encrypted storage. Protect and back it up consistently with the marker,
under operator control, while the service is stopped. Do not delete or
restore old usage state to reset quotas. Use a trusted UTC clock; clock
regression fails closed. Completed/closed-uncertain records older than
93 days are pruned on admission, unresolved records are retained, and
250,000 rows is a hard fail-closed capacity ceiling. Retention and archival
for accounting/legal requirements are out of scope.

If an uncertain marker or reservation remains, stop the gateway and all
backend processes or independently establish that every backend is idle
and no other process can dispatch. Investigate the issue. Only then use the
operator CLI with the existing config and state:

    INFINITO_SHARED_INFERENCE_ENABLED=1 python -m infinito3.shared_inference_http /private/w9.json /private/w9-state --reconcile-backend-idle

The command requires the same private state directory and exclusive service
lock; it closes unresolved reservations without refunding them and removes
the marker. This is explicit operator attestation, not automated proof of
GPU idleness. The service must subsequently be started explicitly.

## Usage reports

A client can GET /v1/infinito/usage with its dedicated inference Bearer
credential. The account comes exclusively from authentication, not query
parameters. Response includes the plan, current UTC day/month, used and
allowed quantities, completed and unknown-outcome counts and reported
backend tokens. No other tenant's or global totals are returned. The route
shares bounded ingress with inference; it has no payment or account-edit
action. Global totals can be read offline by the operator:

    INFINITO_SHARED_INFERENCE_ENABLED=1 python -m infinito3.shared_inference_http /private/w9.json /private/w9-state --show-global-usage

No public operator endpoint is introduced. The existing Cognitive profile
and worker consent/budget controls are independent and remain required.

## Scaling and validation

This is one host, one lane, one private state directory and one authoritative
ledger. It does not coordinate across different servers, independent SQLite
files, replicas, or GPUs. Before horizontal scaling, use a shared durable
reservation service with atomic global and per-tenant admission, fenced
worker claims, authenticated control plane and audited recovery. Do not
give each GPU a full copy of the same tenant or global allowance.

Run:
    python -m pytest tests/test_shared_inference_v3.py tests/test_shared_inference_quota_v3.py -q

Tests use fake backends and real local SQLite state; verify each quota,
global admission under concurrent transactions, plan changes, time
boundaries, clock regression, conservative recovery and account-only
authenticated reports. No paid models, real GPU or financial transactions.
Actual load tests, backend privacy/isolation, robust ledger backups,
automatic credential provisioning/revocation, distributed quotas,
trusted usage metering, a hosted worker executor and subscription/payment
integration remain required before production. The service remains opt-in
and no infrastructure is provisioned by this PR.
