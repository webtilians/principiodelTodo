# S3-B — does source-linked retrieval recover crowded-out evidence?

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

24 histories (four per stratum), sizes 64, 512 and 1024, 72 pairs.
Compare S2 D with D plus MAM-style traversal of authorized source links.
Follow existing validated edges only, never infer from labels or task templates.
Explain whether using native MAM or a research adapter. Primary is S2 exact
action plus required evidence. Require zero previously successful cases lost
across all volumes, at least four net gains out of 24 at 1024, nonnegative
gain at 512, and p95 <=1.5x D at 1024. Show paired losses and wins by stratum,
precision and provenance. If a solved case regresses or gains miss, keep D
as reference and isolate failure. Test revoked, cyclic and cross-account links.
