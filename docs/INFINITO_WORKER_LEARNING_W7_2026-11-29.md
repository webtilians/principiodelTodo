# W7 — Learning from verified execution outcomes

W7 is an advisory, deterministic learning layer on top of W1–W6.
No model training or inference is performed. It does not change worker
permissions, approve a proposal, select a new worker for a W6 policy, claim
a job or modify the cognitive engine's configuration.

## Evidence

Each observation is one terminal job with the server's independent verification
transition, not a worker's assertion. Reconciled, uncertain, cancelled, queued,
running or awaiting-review jobs are excluded. The claim-to-report interval is
derived from the server transition timestamps (elapsed wall-clock seconds,
not CPU/GPU time). Results are grouped by exact account, project and
capability, and limited to the preceding 90 days of verification history.
This avoids attributing one project's success to another project or account.

After verification, the owner can optionally provide one immutable structured
feedback row: model identifier, attested cost in integer USD cents, and a
failure category. None means unknown, not zero. Model and cost values are
owner attestations, not provider receipts or a verified execution ledger.
Do not include secrets, source code or free-form instructions in identifiers.
A rejected result requires a predefined reason. A static review cannot be
attributed to a paid model. Duplicate identical feedback is idempotent;
conflicting feedback is refused. Feedback is stored with the existing sealed
per-account transactional worker snapshot. Older W4/W6 snapshots load with
an empty feedback table. No raw prompt, source or artifact contents are read.

## Recommendation

The owner can query the panel /memory/workers or the existing owner JSON API
with action recommend and a project and capability. The optional MCP tool
worker_recommend requires an authenticated account app with both recall and
task_propose permissions. It is advisory only. Workers' dedicated credentials
cannot read recommendations or submit owner feedback.

Candidates must be registered, enabled and authorized for the exact requested
scope. The score is the Wilson 95% lower confidence bound for the observed
acceptance proportion. An actual recommendation also requires at least five
verified observations, at least one accepted outcome, recent contact (90
seconds) and no running or uncertain job. If nothing meets the criteria, the
recommendation is null. No automatic exploration, assignment or privilege
expansion. Recent contact does not guarantee liveness. Five observations is a
pilot heuristic, not proof of superiority. Non-random assignment, different
task difficulty, correlated observations and selectively verified results can
bias comparisons; the Wilson score is an ordering heuristic, not a causal
estimate. Cost and time are displayed separately, not folded into the score.
Historical model observations are descriptive and only include owner-labeled
jobs; no model ranking or selection is automated.

## Tests and gates

Run `python -m pytest tests/test_worker_learning_v3.py tests/test_remote_workers_v3.py -q`
with server extras for ASGI tests, plus normal regression CI. Tests cover
cold start, verified-only evidence, sparse samples, negative feedback, project
and account isolation, revoked/busy/stale workers, 90-day window, persistence,
feedback idempotency and owner-only API/forms. No provider or production
calls. W4 remains off by default.

Next: actual independent evaluation of recommendations against a fixed
baseline, richer task classification, trusted provider/elapsed-time telemetry
and owner correction workflow, calibrated confidence, integration into the
cognitive supervisor and W6 with no policy bypass. Separate W4 security,
retention/restore/rate-limit and real worker operational gates still apply.
W7 is a foundation for learning, not validated self-improvement or a
trained model.
