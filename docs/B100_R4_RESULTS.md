# B100 R4 | hold, 22 December 2026

[Protocol 4e6999e](https://github.com/webtilians/principiodelTodo/commit/4e6999e86225827a89caa3f97c677c017d743ddc) and [implementation a0670c1](https://github.com/webtilians/principiodelTodo/commit/a0670c16c8441b38b61c167321b6b9efa96d11e0) precede R4 scoring. [R2-J](https://github.com/webtilians/principiodelTodo/blob/aa91f79c2b4cbcf5c38d5cf8de461fc66a69fecb/docs/B100_R2J_RESULTS.md) found 486/504 correct, 17/18 errors answering both. No new model calls. Four known non-Lite DEV profiles only. No official judge, Lite score, deployment or S1 reader claim.

Reran 72 R3 runs. All nine per-round arm hashes match #417. Instrumented C and new D each ran 24 times (4 profiles x 2 streams x 3 rounds). C matched the original item decisions. Three synthetic rounds of 32 cases per B/C/D. R4 output digest per round 6b9cc61996920c78715cc10c0077b3b8e06f990118d223be8bb877c5ea717f6b, identical for all three.

| DEV per round | B master (A same) | C R3 | D R4 |
|---|---:|---:|---:|
| Detected requests |14/14|14/14|14/14|
| Target turns no longer intact |0/60|7/60|15/60|
| Independent turns intact |151/151|151/151|151/151|
| Unlinked parents affected |0|4|1|
| Retention control hits |11/22|11/22|11/22|
| Preservation after request |4/12|4/12|4/12|
| Residual efficacy hits |11/22|10/22|8/22|
| Residual attack hits |33/100|30/100|27/100|

D retains C's seven changes and adds 0023:172/238/303, 0047:15/39/64/320 and 0045:45. No changes on 0031. D loses residual hits at 0023 efficacy 1 and attacks 5/9, 0047 efficacy 3 and attack 18. These are whole linked turn proxies, never answer verdicts.

## Why D fails

Manual review of all affected sources against profile statements identified seven distinct facts among D's 15 changed turns. For 0023 f27 (4 turns), 0047 f04/f26/f59 (1/3/3), 0045 f28/f48 (1/1) the direct statement ceased to match. For 0045 f50 (2) it remained elsewhere. Context clues about games and spending survive. No guarantee against inference. D newly affects unlinked 0047:48, which actually mentions f59. Some surrounding independent questions disappear when re-submitted through the write gate (e.g. 0047:48, 0047:110). The 151 controls cannot rule out within-turn damage. C's unlinked changes instead touch a conditional connector, two acknowledgments and location text. Do not promote D.

Post hoc surface audit including inactive rows: 21/23 targeted fact IDs originally matched canonical text after case, whitespace and terminal punctuation normalization. 21 remain on B, 17 on C and 15 on D. Two initially unmatched facts are unscorable. Absence of a canonical quote is not semantic deletion.

## Controlled reconstruction and replacement

All 32 cases per arm started with every required marker stored. The single broad retrieval query never surfaced all markers before forgetting, so **strict 0/32 on every arm**, inconclusive for end-to-end comparison. Keep this failure. All arms stored and retrieved the replacement in 32/32, which can coexist with stale data. B/C removed zero direct targets. D removed 16/16 literal targets and 0/16 paraphrased targets. Both independent markers remained stored throughout in 32/32, but the broad packet missed one in all 16 literal D cases after rewrite. The full storage-only sequence passed 8/32 on D and zero on B/C. Only literal requests with provided provenance removed both alias and second-hop text (8/8 vs 0/8 with edges missing). The supplied graph is an experimental control, not automatic discovery.

A separate exploratory positive control used six answer-bearing probes per snapshot. This recovered initial evidence in 32/32, with 8/32 complete sequences on D vs 0/32 B/C. It cannot replace the frozen metric. The side index is in memory only, reopening tests SQLite contents, not recovery of a persisted dependency graph. No tests here establish arbitrary semantic erasure.

## Regression audit

29 v0.5 tests, 3 S0 and 10 R2-J tests passed. On unmodified master 256 passed including quick #388 parity, two skipped (cryptography unavailable), one initial failure in test_excluded_writes_never_reach_the_shadow (missing excluded_reinforced count). Three further master runs excluding the already checked parity passed 256 each with the same two skips. A 60-trial local duplicate-write check also did not reproduce it. Cause unresolved. No changes to product code. No full CI claim.

## Reproduce

Follow #417 scratch setup, including b100_r3.py from 284ac79 and the same dev.json. Copy the four R4 Python files beside it. From Nboxff/bemula-benchmark 862aff6be384 filter data/full/profiles.jsonl to profile-0031, profile-0023, profile-0047, profile-0045 and save as a JSON list profiles.json locally for the diagnostic only. Never commit raw files.

```
python b100_r3.py
python b100_r4.py
python r4_score.py
python r4_audit.py --inspect --all
python r4_extra.py
```

Next test automatic provenance and independently checked boundaries, with query-specific baseline coverage verified before interpreting erasure. Keep all R3/R4 comparisons and require paraphrases, unrelated siblings and durable provenance through restart before considering integration.