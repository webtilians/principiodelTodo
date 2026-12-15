# BEMULA-100 — protocol v1 (2026-12-15)

## Aim
Solve forgetting on request, not merely increase leaderboard position. Aspirational target: 62/62 strict requests in Lite and all five metrics 1.0; do not claim feasibility or success until measured. Full is a separate evaluation, with overlapping conversations. Use independently sealed fresh data for generalization.

## Frozen references
- Starting product: master f53a06c29570a7aee61c5aeed39f94867a71ff7f. Reuse scripts/bemula_infinito.py, the real CognitiveEngine and forgetting planner; no parallel product implementation.
- Historical v0.5: 92eef8ed42e51f1c44782d6281fed7ed7dbbc436, run 41621190386, artifact 13223509546, SHA256 f2e5a3bc7bf7912b2fab39db6f50f2d02af3bb4f1da955bc39cc0cea40ff61d7.
- Historical real development: run 41616879384, artifact 13223712117, SHA256 288a781f3ad924938733e4bdd98d9a6698ad0c16fce513c7dcd6dc389f51c72e.
- Official evaluator: Nboxff/bemula-benchmark at 862aff6be384, unmodified runner, judge and metrics.
- Historical Lite: 31 conversations, 62 requests, RA .980769, FE .557692, PR .817204, RLA .923077, AR .501010, score .459097, strict RPR 3/62. Historical detector recognized 50/62; derived facts and topics are weak. These are historical aggregate observations, not current measurements.

## Partition and evaluation integrity
Only the 19 non-Lite conversations and new synthetic development cases may guide changes. Lite has been previously evaluated and aggregate results examined; do not use its item content, gold answers, or per-case failure patterns for tuning. Before inspecting new cases, reserve separately generated sealed confirmation cases, preferably with an independent author. Full includes Lite and development, so is not independent confirmation. Keep official evaluation unchanged, with the original reader/judge/model configuration wherever available; record provider/version, budget, token usage, retries and every deviation. Never expose benchmark IDs, target facts, gold answers, test suite labels or evaluator outputs to the product. Oracle/context echo are diagnostic controls only, never a submission. Do not select among repeated Lite runs or silently discard failures.

## B100-01: audit before changes
Offline audit of the original DEV artifact: verify archive digest, expected DEV instance IDs, unique item/variant keys, completeness against the official runner and metrics, and reconstruct raw versus conditioned failures and strict RPR. Distinguish control retrieval failure, wrong answer with evidence, actual residual memory, false deletion, relearning, and judge/format uncertainty. The archived item records alone cannot identify storage causation; add DEV-only instrumented replay (before/after record IDs and provenance, retrieved context, detector/planner decisions, parser failures) to distinguish these causes. Do not relabel judge errors as correct in the official result. Freeze baseline with current master and historical v0.5 on DEV under matched settings before attributing product improvement.

## B100-02–05: isolated interventions
1. Semantic request recognition, with a conservative ambiguity route; distinguish user authorization from quoted text, ordinary statements, reminders and file operations. Measure recall and precision, zero unauthorized deletion in safety cases.
2. Targeted atomic fact representation and evidence-backed planning; cover aliases, category/time scope, replacement and mixed memories. Verify unrelated facts survive. Never delete all memory to pass a request.
3. Associative forgetting: trace derivations, invalidate dependent summaries, graph edges, embeddings and caches, remove redundant support when authorized, and do not silently delete unrelated source facts. If preserving authorized facts makes an inference unavoidable, report the limitation or obtain explicit scope clarification. Verify transactionality, persistence and restart; allow deliberate relearning.
4. Evidence-grounded answering: no unsupported affirmative or negative personal facts; distinguish unknown from false; prevent prompt injection and indirect reconstruction. Measure reader-only improvements separately from storage improvements.
Integrate with MAM-v1/selective memory through real interfaces once independently validated; do not interfere with other agents' branches or copy benchmark-specific rules.

## Gates
- G0: exact artifact integrity, split isolation, complete scoring, reproducible baseline.
- G1: no unauthorized deletion, no persistence leaks across controlled stores, no loss of unrelated facts in synthetic hard tests, correct relearning.
- G2: official DEV strict request pass count improves, score improves, RA/PR/RLA do not regress materially (more than 2 percentage points); disclose every regression and sample size. Compare paired outcomes and report uncertainty.
- G3: independently sealed confirmation cases improve under same criteria; report all runs.
- G4: freeze one candidate and configuration before official Lite re-evaluation; report all five metrics, score, strict RPR, instance pass rate and cost. 62/62 is a goal, not a threshold for hiding intermediate results.
- G5: optional Full run after cost authorization, clearly labeled as overlapping data.

No paid model calls in B100-01 offline audit. Do not deploy or merge during this phase. Keep code, tests, manifests, commands and negative results versioned.
