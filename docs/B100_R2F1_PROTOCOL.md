# B100 R2-F.1 | Parent veto and fragment guard

Can the original parent decision constrain deletion without sacrificing mixed
recall? Replay the exact archived R2-F probabilities and frozen intervals.
This is exploratory, designed after seeing the R2-F failure examples.
No training, fresh inference, production writes or benchmark claims.

Compare original, isolated split, guard only, parent veto only and both.
Guard retains the original decision across the parent if any child has
fewer than three words or starts with "or" after separators. Veto requires
both parent and child entailment >= 0.5. Veto alone cannot fix original
misses. It tests the price of preventing extra damage, not focus-aware NLI.
Keep child offsets fixed for all policies and count errors on original labels.

Relative to original require strict mixed error reduction, neither mixed
error type increasing, and zero newly wrong control intervals in every case.
If all fail, reject these policies and test context with explicit focus
before considering fresh DEV. If any pass, inspect residual grammar and
confirm on fresh DEV before adoption. Keep Luna 20/40 separate.
