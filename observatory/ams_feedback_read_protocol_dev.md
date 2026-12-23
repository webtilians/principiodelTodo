# AMS DEV: restricting prior usefulness to read-time selection

Reuse the two synthetic feedback/public-phrase DEV banks and fixed schedules from
the prior write test. This time store all originals and never mutate them.
At each earlier ingress checkpoint only the top result can get positive simulated
feedback if the labelled prior question actually needed it. At evaluation take one
hybrid top-eight pool per question. Compare normal greedy packing, prioritizing
one latest positively marked *candidate* regardless of the question, and using
the mark only for the exact prior wording. Both signal arms can only prioritize
a member of the same pool, never inject a record. Cap of 355 or 525 bytes using
whole serialized occurrence+source+body, independently of write budget.
Same bytes, pool and no model inference, output contains evidence IDs only in the
trace. Measure gains/losses in repeated versus unseen questions, all original
records unchanged, and no new losses for each scope as the acceptance criterion
(together with nonzero repeated gain in both banks at both capacities).
No paraphrase/revision safety result, user clicks, hosted models, or deployment.
Exact wording resolves repeat membership only in this fixture, not real identity.
Freeze before running.
