# B100 R2-G | Target attribution on known DEV

Does an instruction-tuned reader follow the target when the parent stays fixed?
Stacked on #344 for frozen R2-F offsets, normalized requests and review code.
Run FLAN-T5-small locally on the Actions CPU, record resolved revision. No
review labels during inference. Unchanged R2-E.2 lock and packet digests.

Use greedy first-step yes vs no logits (ties keep), same model and question
for whole parent, isolated child and child with parent context. Unsplit units
always reuse the original question. For contextual yes, ask for a verbatim
quote. Primary policy requires a unique exact substring within the target
containing a word. Store half-open turn offsets. This checks provenance only,
not semantic sufficiency. Report ungated context separately. Score whole
child decisions, never delete data.

Evaluate all 693 parents using R2-F interval definitions. For each mixed
parent form all opposite pure child pairs (ignore uncertain characters,
exclude ambiguous children). Report both correct, inverted and same decisions,
and parents with every eligible pair correct. Report excluded parents.
Compare primary against same-reader whole and isolated arms. Require more
correct pairs than isolated, fewer mixed errors than both arms, neither
mixed error type higher than whole, zero newly wrong control intervals vs
whole and fewer than 8 mixed errors (historical R2-F isolated reference).
Reject degenerate agreement and report all controls including profiles 0054
and 0069. If rejected, inspect attribution vs quote failures before changing
architecture. If passed, test fresh DEV. This cannot validate Luna, MAM or
production. No tuning on this set.
