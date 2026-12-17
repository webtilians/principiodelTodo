# MAM-S1.7A | Retrospective responsibility audit

Freeze before writing or running the audit. This is post hoc analysis on
consumed S1.6 outputs, not a rescore of S1.6 or an independent confirmation.
No model calls, no deployment, no edits to historical readers or scores.

Question: which obligations can be shifted from model to code without
losing a checked success on the same recorded inputs? Require the same
S1.6 hashes and S1.5 preflight. Replay unchanged structured 336 and
baseline 56/60 + 26/30 session states. Check by ID and step.

For each of 90 session states at the original history, compare:
- Original S1.6 protocol, including invalid citation failures.
- A deterministic negative control: accept any single uniquely identified
  candidate event if its citation passes the independent S1.5 literal
  guard. Otherwise leave pending. No semantic decision.
- Cite by code: keep the original model event choice or abstention, bind
  it to a valid exact literal from S1.6 candidates, shortest then earliest.
  Invalid or unsupported choices count as errors.
- Skip empty candidate sets: as above, but emit pending without using
  the saved decision if no admissible evidence exists. Only this last
  arm may count a possible avoided decision call. Keep extraction costs.

Report by panel, wrong links, misses, invalid, paired regressions, baseline
and candidate matches, simulated withdrawal damage and saved decision
requests. Do not equate requests to token savings. Require zero lost S1.6
wins, zero invalid, wrong links, misses and damage, and all 426 correct
for a candidate to merit fresh validation. No gain offsets a regression.
Failure of the deterministic-only control identifies cases needing further
semantic discrimination. No offline pass authorizes integration. Shared
observed trajectories cannot establish new prompt behavior. A fresh live
trial requires a separately frozen protocol and unseen cases.
