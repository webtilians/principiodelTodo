# MAM-S1.1 | Output contracts and target isolation

[Archived S0 audit](MAM_S11_AUDIT.md) precedes this protocol. Freeze
commit, dataset, prompts, parser, metrics and negative tests before any
new model call. No tuning or rescoring. Known DEV stays closed on failure.

New synthetic tasks for gpt-5.6-luna, temperature 0, reasoning none, no
retries, two workers. Use 220 calls with completion caps 48/16/16/2048.
Each comparison uses the same two facts, context and four forget scopes.

* Paired JSON: three topics x four requests x two orders x seven mappings.
  Require exactly letter and text, matching a single printed option.
  Invalid or truncated answers count wrong. Score 168 answers, plus perfect
  items out of 12. Do not equate 168 presentations with 168 independent items.
* Independent binary: same 12 items, two separate JSON boolean calls each.
  No letter mapping. Score both correct per item, extra and missed removals.
* Context: six event introductions, each with a dependent detail and
  independent neighbor, in both orders. Require 24 correct and five
  stable ledger rebuilds. Binary and JSON differ in task and exposure.
* Extraction: 12 new two-clause and 12 single-clause inputs using S1
  literal instructions. Score exact partitions after outer whitespace
  stripping. This is separate from target selection.

All four arms require perfect scores (168, 24, 24, 24). Incomplete
transport is inconclusive. Any failure blocks new DEV inference. Report
which component failed without relabelling or changing the gate. If all
pass, only the S1 extraction replay with unchanged NLI and S0 criteria
is eligible. No automatic production writes or adoption.
