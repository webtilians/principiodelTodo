# B100 R2-H | Four-way sibling choice, known DEV

Question: can an explicit choice improve on R2-G without new collateral
errors? Stacked on #345 to reuse exactly its reviewed data and baselines.
No memory changes, training, fees for inference, MAM, Luna or Lite claims.

Freeze before inference: pin the code commit including prompt, model revision,
scorer and tests. Generate a SHA-256 manifest from locked packets, reviews,
R2-G base artifact and every ordered prompt. Run tests and a dry scoring pass
before the model job. Give inference only the reader and blind prompts.
Recompute the manifest at scoring. Do not tune, discard or repeat bad results.

For each of 693 parents use every unordered pair of R2-F children, including
uncertain and same-label pairs. Hold parent and normalized statement fixed.
Ask in both orders. Greedy first-token FLAN-T5-base logits over A first,
B second, C both, D neither. Ties invalidate the pair. Reverse the second
answer into original coordinates. For each child require unanimity across
both orders and every sibling. Otherwise use the archived whole decision,
also for unsplit units. Report fallback and direct order disagreement.
No labels enter selection. Count uncertain overlap as in R2-F.

Three synthetic topics each exercise first, second, both and neither. Require
all 12 correct in both orders. Even if failed, retain DEV as diagnostic only.
Report direct stable accuracy by class and final opposite pairs after aggregation.
Require stable correct decisions on every pure same-label pair, no order
disagreements on pure opposite pairs, and more than 7/14 final opposite
pairs correct. Require fewer than 8 mixed interval errors, at most 7 misses
and 4 damages (R2-G quote), and no new control errors of either type vs
R2-G whole. Include 143 and 155 in interval counts. All gates conjunctive.
If passed require fresh DEV before adoption. If rejected distinguish order
bias, over-selection and fallback before considering a different reader.
Repeated DEV and dependent pairs cannot establish generalization.
