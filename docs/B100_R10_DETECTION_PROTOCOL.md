# B100 R10 | forget-request detection on unseen phrasing, protocol draft 2026-12-22

Status: **draft, not approved, nothing run.** Written after R9 ([results](https://github.com/webtilians/principiodelTodo/blob/72298a6/docs/B100_R9_RESULTS.md), PR #423). No production change, no merge, no Lite evaluation.

## Question

R9 found the forget-request detector (`ForgetRequestDetector` plus `OverlapForgetPlanner`, `src/infinito3/forgetting.py`, master ddf2dce) flagged 10 of 20 benchmark requests on fresh conversations, against 73 of 73 on the 19 known DEV conversations. Read-time suppression (R6 to R8) acts only after a request is detected, so detection is the first gate. Is the rule detector's recall on unseen phrasing really about half, which request styles and types fail, and can a change raise recall on sealed fresh requests without raising false alarms? A false alarm is costly: the message is refused and the engine purges what it resembles.

## Baseline

C0: the master detector unchanged (rules only, English and Spanish, no LLM while storing ordinary messages). The 10 of 20 figure comes from 7 conversations in one seed family, so its 95% Wilson interval is roughly 0.30 to 0.70. It is a signal to check, not a finding.

## Phase 1: diagnosis (known data only, no claim)

Uses the 19 DEV conversations (73 requests) and the 7 R9 conversations (20 requests). **The R9 conversations are consumed as diagnostic and tuning data from this point and can never be confirmation data.** Steps, in this order:

1. Recompute C0 detection on all 93 requests, split by the official metadata `request_style` (direct, polite, indirect, imperative, implicit) and `forget_type` (F1 to F6), without reading request text. Report recall per style and type with Wilson intervals, DEV against R9 separately.
2. Measure C0 false alarms on every non-request user turn of the 26 conversations (control and forget sessions). Report the count and the rate.
3. Only then read the missed requests, to describe failure families in writing before designing anything.

Output of Phase 1: a short table, a list of failure families, and a frozen list of candidate detectors with exact rules. If C0 recall on R9 styles that are not `implicit` is already 90% or more, and the shortfall is mostly `implicit`, the plan changes (see below).

## Candidates (frozen at the end of Phase 1, before any sealed data exists)

- C0 baseline.
- C1: C0 plus extended rules for the failure families found in Phase 1. Standard library only, no LLM on the storing path, English and Spanish.
- C2: C0 plus an optional second stage that asks an LLM about a message **only when a cheap pre-filter flags it** (addressed to the assistant, mentions memory, records, privacy or "about me"). Off by default, behind a flag, never on ordinary messages. Only built if Phase 1 shows failures that rules cannot cover.

No candidate may use benchmark ids, gold answers or evaluator output. Rules are not shaped to single messages.

## Phase 2: sealed confirmation

- New data, never used: requests-only generation with Bemula's own request generator at 862aff6be384 (or an equivalent unchanged official function), balanced over the five styles and six types, at least 200 requests, plus at least 1,000 benign user turns including hard negatives (reminders such as "don't forget", "delete" about files, third-person "forgets"). Seeds chosen by Enrique in chat. Generator model from a different family than any model used while writing candidates. SHA-256 of every file committed before any candidate is run. Nobody reads the files before scoring.
- One run per candidate, report all. Failed generations are reported, not retried selectively.

## Gates

- G0: Phase 1 table and failure families written and frozen before sealed data exists.
- G1: **recall gain** on the sealed requests: candidate recall at least 15 percentage points above C0 and at least 90% overall, with the Wilson lower bound above C0's point estimate.
- G2: **false alarms** on the sealed benign turns no higher than C0 by more than 0.1 percentage points, zero new false alarms on the hard negatives that C0 handled correctly.
- G3: no change to `SensitiveInformationFilter`, core stays standard-library only, `python -m pytest tests/test_*v3.py` stays green, new tests cover each rule family. Teams files untouched.
- G4: only after G1 to G3 pass, replay the R9 conversations through the detector change at the R8 harness and report whether strict passes move. Not a claim, a check of the chain.

## What would change the plan

- C0 recall on sealed fresh requests is already 90% or more: the R9 gap was noise or specific to those seeds. Detection is not the bottleneck; go back to why strict stayed at 0 (R9 diagnosis).
- Gain only on `implicit` requests: rules cannot reach them; decide whether C2 is worth an LLM call per flagged message, or accept the limit and document it.
- Recall rises but false alarms rise past G2: do not ship; the cost of a wrong purge outweighs the gain.

## Cost

Phase 1 is offline and free. Phase 2 generation is requests only, orders of magnitude smaller than R9 (no dialogues). The 5 EUR cap Enrique set on 2026-12-22 covers R9 and R10 together; the R9 generation spend is not yet verified against his DeepSeek dashboard, so remaining budget is unknown until he checks it.

## Open decisions for Enrique

1. Approve Phase 1 (offline, free) now.
2. New seeds for Phase 2, when Phase 1 is done.
3. Generator model for Phase 2 (default deepseek-v4-flash is also the official judge; offline gate uses no judge).
