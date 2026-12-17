# B100 R2-I | Synthetic label and position audit

Can the reader follow semantic changes independently of letters and line
position? No DEV access. Freeze source, scorer and 168-prompt digest before
inference. Three topics x four expected meanings x two sibling orders x
seven mappings. Baseline A/B/C/D first/second/both/neither, three cyclic
letter rotations with meanings fixed in place and three meaning rotations
with letters fixed. Parent text stays fixed. Include the same R2-H examples.
A constant winner on one axis across all prompts identifies a response
pattern, not its causal mechanism.

FLAN-T5-base uses pinned R2-H first-token A-D logits. Ties invalid. Report
mean correct minus strongest alternative logit and raw letter, line and
meaning counts. Luna uses gpt-5.6-luna temperature zero, one answer per
prompt, at most 168 calls, 8 output tokens each, no retries. Parse only a
single A-D after stripping whitespace. No assumed access to Luna logits.
Report each model separately, no comparison of uncalibrated confidence.
Missing calls invalidate a run. Responses outside the schema count wrong.

Require 168/168 and all 12 items correct across every mapping and order
before a separate DEV proposal. Report stable decoded choices even if
wrong. Reject collapse. Failure means review format or retire that reader
for this task. R2-I never launches DEV or changes production.
