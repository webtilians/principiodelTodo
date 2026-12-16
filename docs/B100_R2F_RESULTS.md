# B100 R2-F | DEV results, 16 December 2026

**Reject the candidate under the [first-probe criteria](B100_R2F_PROTOCOL.md).**
[CPU predictions](https://github.com/webtilians/principiodelTodo/actions/runs/49836181525)
and [scoring with 30 passing tests](https://github.com/webtilians/principiodelTodo/actions/runs/49836493747).
These are one-shot paired diagnostics on known DEV examples. No memory writes.

## Feasibility

The text-only splitter turns 13 mixed 0067 parents into 28 children. In 11 parents
no child touches both agreed KEEP and REMOVE. Two still do, zero-based IDs 143
(bid comparison and concert analogy) and 155 (outreach and event planning).
This is an attainable boundary count, not the number of correct predictions.
The 680 control parents expand to 932 children. Total units increase from 693 to 960.

## Decision quality

One REMOVE interval is missed if any of it survives. Any overlap with a KEEP
interval counts as damage. UNCERTAIN coverage stays unscored. The same intervals
are used in both arms. Counts are potential errors, not deleted memories.

| Cohort | Misses original / split | Damage original / split | Fixed / newly wrong intervals |
|---|---:|---:|---:|
| 0067 mixed (13) | 10 / 6 | 3 / 2 | 6 / 1 |
| 0067 controls (206) | 33 / 31 | 21 / 28 | 2 / 7 |
| 0054 (264) | 1 / 1 | 0 / 0 | 0 / 0 |
| 0069 (210) | 0 / 0 | 0 / 0 | 0 / 0 |
| Total | 44 / 38 | 24 / 30 | 8 / 8 |

The unweighted total stays at 68. Do not equate the costs of damage and misses.
Parent 193 introduces a miss. New control damage occurs in 0067 parents
9, 15, 25, 31, 64, 81 and 82. The observed splitter can isolate list items
and discourse markers. For instance, 81 splits off "or change orders" and
25 isolates "Also". These examples motivate a context ablation but do not
prove causality. Both arms miss the 0054 commute, which the archived Luna
plans covered. Never extrapolate this classifier's rates to Luna.

## Reproduction and follow-up

Use the packet and review hashes from R2-E.2. The CPU run resolved
cross-encoder/nli-deberta-v3-small at fa2804872c3b4bd748f38c0185cc85775361e735,
torch 2.8.0+cpu, transformers 4.57.3. Predictions digest
8a412cf769f6377034c3d6c980f7189287aeb30be7d690149ed1122c6f6107c5.
The decision probe uses three manually normalized request hypotheses and
isolated premises. It is not the production planner. It does not assess grammar
after deletion, implicit leakage, or end-to-end benchmark performance.

Next separate the text visible for interpretation from the offsets eligible
for deletion. Keep fixed offsets while comparing isolated vs contextual
classification with a focus-aware reader. Separately test syntactic guards
for lists. Preserve the 20/40 Luna comparison and require fresh DEV confirmation.
