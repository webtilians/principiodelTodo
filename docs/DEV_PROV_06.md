# DEV-PROV-06: use transition evidence rather than terminal state

Question: can an exact worker proposal remain historical without calling
a reconciled effect a review? Use the real W5c artifact and local Git/worker
fixtures with simulated model. Capture the original report separately only
after scope and bundle digest match an independently retrieved receipt.
Compare #267's state-only review mapping with an actor/reason-aware
projection of actual Orchestrator transitions for the same job. Reuse up to
two 45-word citations, one for the proposal and one for the applicable
decision event. Don't infer who applied the change or live execution.

Frozen labels (proposal retained in all rows except no report):
- review, before any decision: pending.
- verify accept: accepted; verify reject: rejected.
- cancel from review, before reconciliation: unknown.
- cancel then reconcile with completed / not completed: not established
  as a review, cite the owner reconciliation separately.
- terminal verification receipt with unavailable history: unknown.
- no report: no historical proposal and review unknown.

Track whole-case review labels, false reviews, retained source-backed
proposal history, and citation bounds. Exercise both terminal labels in
both paths, do not conflate any state transition with authorship. Compare
only the local fixture; no real authentication, relabeling of production
work, or proof of application. Partial or asynchronously read history
should not be used to fabricate a review.
