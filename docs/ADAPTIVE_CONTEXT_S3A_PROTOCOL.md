# S3-A — can we accelerate D without changing a single packet?

Frozen 2026-12-17. Parent 5353e762dadae0f5f1e071bc4005d2a4ef7d11af (S2). Isolated observatory research only.
No production writes. Unchanged S1 GPT-2 tokenizer, controls, reader and total
2,000 input tokens. Fresh S2-style nested synthetic histories, balanced six
strata and half deep resume. Never reuse consumed seeds. Use existing S2 generator
on fresh seeds and preselect first cases by generation order per stratum, balanced
resume. Use one process, fixed randomized paired order (seed 31017), warm models
once, measure wall ms including retrieval and reading, excluding prior checkpoint
write. No cross-case cache. Log contention if arms on same machine. No labels in
selection. Publish a separate manifest with input, code and config hashes before
measurement. Count errors or missing as failures. No tuning on measured histories.
Report per-size paired counts, p50/p95 nearest rank, token maximum, safety and errors.
Zero forbidden strings, blocked IDs, future/foreign/revoked evidence, budget breaches
and execution errors required. Any violation blocks advancement. Report all outcomes.
No superiority claim vs RAG or release approval. Independent confirmation with
semantic RAG at equal budget and a combined beta gate required before live use.

12 histories (two per stratum), sizes 64, 512 and 1024. Compare unmodified S2 D
vs optimized D with identical SQLite checkpoint semantics, no selection changes.
36 pairs. Primary equality: serialized input bytes, ordered evidence IDs, actual
token counts and reader answer identical for every pair. Independently recount
final tokens. Require >=3x p95 speedup and optimized p95 <=150 ms at 1024.
If equality fails reject optimization. If speed misses, profile before beta.
Additional unscored edge tests for JSON escaping, Unicode and budget boundaries.
