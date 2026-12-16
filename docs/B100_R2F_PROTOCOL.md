# B100 R2-F | Paired diagnostic protocol

Stacked on 61ac875. Exploratory DEV only. The authors saw examples and aggregate errors
before designing these rules. Freeze the first probe before measuring. Do not tune it
on the same labels. Lock e39914de606771a9a54eaa16d6db5d9d8d6ffc6ed96fa3a3c2ccfaee0793f83e.

1. For each of the 13 original mixed spans in 0067, check whether any child still
   touches both agreed KEEP and REMOVE. Exclude uncertain characters. Report the
   count of parents with unavoidable errors and the number of pieces. This is a
   representability test, not classifier accuracy.
2. Keep the 206 other spans, 0054 and 0069 as regression controls. Use the same
   text-only splitter everywhere. Do not cut at annotation offsets. Original gaps
   stay outside the scored domain.
3. Independently estimate decision quality with a CPU NLI probe. Compare original
   units against their children. Use the same request-only hypothesis, model revision
   and entailment probability >= 0.5 for both. Score each unique premise once per
   request. Evaluate a miss if any REMOVE interval is not fully covered and damage
   if any KEEP interval is touched, on unchanged R2-E.2 intervals. Report both
   counts per cohort and regressions even if offset by improvements elsewhere.
4. Require fewer blocked mixed parents, fewer mixed errors, no increase in either
   error type and zero newly introduced control errors to advance. Inspect residual
   fragments for usability separately. No production writes, paid inference,
   claim about Luna, or Lite score. The preregistered Luna 20/40 control is separate.
