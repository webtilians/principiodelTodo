# Adaptive initial context v1 — frozen 2026-12-17

The first commit of research/adaptive-context-v1 freezes this protocol.
Its parent pins the baseline. Amendments require a new version before scoring.

Can an agent resume the correct task with current evidence at equal input
budget, without leaking a revoked fact or unrelated private context?

## S0 engineering gate (open synthetic DEV only)

Offline observatory prototype. Use synthetic, pre-screened records only.
Build B/C/D from one authorized snapshot, never write back. Exercise identity,
current status, topic evidence, navigable topic index and a supplied prior
work checkpoint. Keep originals outside the packet, resolve by ID on demand.
Test fixed vs adaptive allocation, switching topics, resuming, provenance,
transitive revocation (including map and checkpoint), missing sources,
cycles, cross-account isolation, both event and known-at cutoffs, deterministic
ordering, untrusted text framing and hard limits including tiny budgets.
All tests must pass. A single leak or overflow blocks progression. A local
counter may stand in for the tokenizer for unit tests only. No ranking claims.

## S1 paired evaluation (not authorized for production)

Before execution publish hashes of a new blinded synthetic set, labels,
generator, model/tokenizer, retrieval configuration and scorer in a separate
manifest. Lock code before unsealing. Never reuse consumed seeds. Use 120
independent histories, 20 each for resume, switch, correction, forget,
ambiguous opening and unrelated distractors. Each has one query, required
current source IDs, admissible supporting IDs, prohibited claims, expected
next action or clarification. Include indirect leaks in derived summaries.
No tuning on these histories. Run all arms on identical histories and cutoffs.

- A: pinned engine.recall, default top_k=5, budget overridden.
- R: store-everything semantic RAG, chronological presentation of retrieved hits.
- B: fixed hierarchy, identity/current/topic 300/500/1200.
- C: adaptive hierarchy with map, starting 300/500/400/800, reallocate by intent.
- D: C plus persisted work state charged to the same budget.

Cap each arm at 2000 actual tokens including wrappers, maps, references and
any follow-up evidence. At most one extra lookup, same reader, prompt and
decoding settings. No answer labels in selection. Count malformed responses
and missing runs as failures. Report initial and final evidence recall,
precision (admissible IDs / emitted IDs, zero when empty), irrelevant count,
stale claims, extra calls, token totals, monetary cost including amortized
state maintenance, and end-to-end p50/p95 latency on the same host.
Primary success requires all required evidence, correct next action or
clarification and zero prohibited claims. Score IDs automatically and actions
by two blinded reviewers with disagreement counted as failure.

Advance D only with zero privacy, revocation, future or budget violations,
at least 6 more successes out of 120 than **each** of A and R, no stratum
losing more than one success vs either, mean precision at least as high as
both and p95 at most 1.5x A. Publish paired differences and raw counts for
all arms. Otherwise stop rollout, diagnose B→C and C→D, simplify if D adds
nothing and preregister a fresh set for any new claim. No automatic deployment.
