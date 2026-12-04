# MAM DEV: Spanish retrieval-to-validity check

Question: does effective time and revision lineage still improve answers
when neither document selection nor event metadata is supplied?

Freeze the new Spanish DEV examples and labels before the reader. These
are hand-labeled by the experiment author, not independent human evaluation.
Use actual SQLite hybrid retrieval with its local hash provider; scope is
given in the question, not trusted as a pre-filter in storage. Filter by
record availability at the stated cutoff before indexing the test snapshot.
Retrieve the top two quotes and share the first 45 whitespace-delimited
tokens of each with each raw-text arm (not a production tokenizer). Raw
arms get no hidden dates, gold IDs or scope labels; received time is ordinary
record metadata. Annotated full-corpus and retrieved-unclipped references
are diagnostics, not competitor scores. Report clipping/missing evidence
separately. Measure exact status/date, wins and losses versus a typed
control on the same extracted fields, and stale-active answers.

Gate: gains, zero losses, no known revoked date returned as active.
Failure means no integration; identify whether ranking, budget, or text
interpretation needs work. No sealed CONFIRM, paid provider, product or
workflow change. Nine or more diagnostic cases are not a market comparison.
