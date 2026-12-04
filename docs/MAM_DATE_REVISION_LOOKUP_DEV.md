# MAM DEV: one targeted revision lookup under a fixed evidence budget

Test on fresh synthetic Spanish corpora whether one query for changes to a
retrieved confirmed revision improves date and status over the same state
reader with ordinary hybrid ranking. Freeze this protocol and the case
labels before the candidate. Keep one original confirmation and at most
one other memory, each with a 45-whitespace-word visible quote. Only select
linked, effective text in the same project and event. Compare with plain
hybrid, the same directed lookup without scope checking, and a full-corpus
typed reference; do not infer general recall from this synthetic bank.
Track exact answer, trust regressions and explicit obsolete answers.
Candidate must improve, lose zero control hits and never return a known
revoked date as active. If failure comes from missing confirmation anchors
or more than one linked revision, publish that limit and do not integrate.
This is a fixed-output context budget, not equal storage or latency.
New isolated branch, no production or CONFIRM changes.
