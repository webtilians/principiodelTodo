# AMS DEV: pack complementary evidence without widening retrieval
Frozen 17 Dec. Replay exact Rust and PostgreSQL Spanish sets already in the
branch, E5 top five, same 355/525 byte caps, 8 orders. Compare lexical coverage
and existing greedy to three controls: append a known topic companion to
the baseline without displacing anything; anchor the highest-ranked note that
the baseline selected and reserve its same-topic companion by replacing other
notes if needed; and do the latter only if the question contains an additive
cue ("y", "además", "también", "junto con"). The topic is the chapter for Rust
and the existing pair metadata for PostgreSQL, never query-specific gold.
Only use an already ranked companion, ignore blank topic, and fall back to
unchanged selection if no companion fits. Report evidence by Rust/PG and query
stratum, completions, per-case gains and losses. General promotion requires
no evidence displacement at either cap and improvement in both corpora.
No benchmark or production data, no additional searches and no threshold tuning.
