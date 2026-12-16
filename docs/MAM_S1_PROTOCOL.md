# MAM-S1 | Frozen synthetic gate before semantic extraction

Stacked on S0 #350. Does replacing dependency boundaries with Luna
boundaries improve independent retirement? No production operations.
No DEV download or prompt before a successful synthetic job. Pin checkout
to the preflight commit. Record the synthetic manifest before inference.
Never repair outputs, move thresholds or rerun failed examples to pass.

## Synthetic validation

New examples authored for this run, separate from R2-I. The frozen suite
in scripts/mam_s1.py contains three topics, four statements each, two
orders and seven mappings: 168 prompts, 12 underlying items. Require
168/168. Require exactly one uppercase letter after whitespace stripping
and a normal stop. Full options fail even if semantically correct.
Additionally test the actual extraction contract with 12 two-claim and
12 single-claim examples. Require 24/24 exact partitions, preserving text,
order and punctuation, ignoring only outer whitespace of chunks.
Four JSON batches of six. Both checks run independently, all must pass.

gpt-5.6-luna, temperature 0, reasoning none, no retries, two workers.
Caps 16 tokens for choices, 2048 per synthetic extraction batch. Archive
finish reasons and raw stripped strings. Transport failure is incomplete.
On rejection publish counts and stop before DEV. No post-hoc rescoring.

## Conditional replay

Only after a pass verify the synthetic artifact again. 0067, 0054, 0069
in S0 order, six strings per batch, 4096 output tokens. Send only parent
text and identical extraction instructions. No request or labels. Any
nonliteral or incomplete partition invalidates the run. Intervening
whitespace belongs to the following unit. Reuse S0 NLI, ledger, five
rebuilds, metrics and frozen A reference. Compare to S0 B/C/D descriptively.
Require all 13 mixed parents separable, fewer than eight mixed errors,
at most two mixed damages, no new control errors vs A and exact replays.
A pass needs new DEV confirmation. A failure requires separate attribution
of boundary and selection errors. This does not measure implicit leakage.
