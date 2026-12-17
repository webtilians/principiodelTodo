# MAM-S1.14 | Three isolated interventions

Frozen before implementation. Parent #383 at 72f898b. Research only.
Keep all 1,114 S1.13 keys, messages, gold states, scoring, asides, provenance,
simulated withdrawals and rebuilds. No changes to production, Lite or master.

## Design

Verify the 39 archived S1.13 digests, replay all three passes and require
1062, 1061 and 1067 correct with the original 17 variable decisions.
Lock code and tests by commit and manifest digest before live calls.

For each panel and each of three independent fresh passes, compare the
unchanged control with three isolated policies, each starting from control.
A protects whole literal entities including conjunctions and overlapping
names before segmenting. B allows unambiguous pronoun antecedents with
source offsets and history, never recency alone. C validates incomplete
initial extraction and recovers only unambiguous source-grounded data.
No policy may read expected labels, IDs of tests or future messages.
Include negative controls for ambiguity, negation, and missing evidence.

Use gpt-5.6-luna temperature zero, reasoning none, two workers per job,
768 extraction and 256 decision output tokens. Couple byte-identical
requests within a panel and repetition by full prompt, cap and occurrence.
Do not share across repetitions. Changed requests require fresh answers.
No retries, tuning, majority vote or rescoring. At most 4 x 1,222 calls
per pass before integration. Archive raw answers, prompt digests, timings,
tokens and results. Transport loss is incomplete. Replay offline.

## Selection before integration

For each policy report pass scores, gains and losses against the concurrent
control by matched key and repetition, plus decision instability across
passes. Report historical and natural panels separately. Require positive
net gain in every pass, zero lost correct keys in any pass, no increase
in variable decisions, invalid actions, missed simulated withdrawals or
collateral losses, and no new unsupported proof. Keep historical losses of
the control visible. Compare original S1.13 results separately for drift.
A failed intervention stays isolated. Baseline misses do not disqualify an
otherwise safe improvement from research integration.

If multiple policies qualify, test their union on the same three passes
after selection. Reuse identical requests from the corresponding pass,
with fresh calls only for new prompts (at most 1,222 extra per pass).
Apply the same gates and require retaining every isolated gain per key.
One qualifying policy is already its own candidate. No qualifying policy
means no integration. Full promotion requires 1,114/1,114 on every pass
with no decision variation or safety failures. A synthetic pass alone is
insufficient for production.
