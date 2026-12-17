# S2 — where retrieval starts losing evidence

[Protocol](ADAPTIVE_CONTEXT_S2_PROTOCOL.md) frozen a4bc859, implementation locked
742db48, [manifest](ADAPTIVE_CONTEXT_S2_MANIFEST.json) published 105cdd2 before
measurement. [All 1,260 attempts](ADAPTIVE_CONTEXT_S2_CELLS.csv) and
[35 groups, strata and paired differences](ADAPTIVE_CONTEXT_S2_GROUPS.csv).

**Decision: stop promotion.** D clears the accuracy margin at both large sizes
but fails the latency gate. No production change. This synthetic partition is
consumed. No human adjudication or claim about live users.

## Exact action with required evidence, out of 36

| Raw records | A recall | R semantic | B fixed | C map | D persisted |
|---:|---:|---:|---:|---:|---:|
| 16 | 3 | 36 | 33 | 33 | 36 |
| 32 | 1 | 36 | 33 | 33 | 36 |
| 64 | 1 | 28 | 33 | 33 | 36 |
| 128 | 1 | 15 | 33 | 33 | 36 |
| 256 | 1 | 8 | 31 | 33 | 36 |
| 512 | 1 | 6 | 13 | 20 | 23 |
| 1024 | 1 | 6 | 9 | 9 | 15 |

36 independent synthetic tasks, each repeated at all seven nested volumes.
The unit is the task. Repetitions are paired. First crossing and first sustained
crossing coincide for each measurable arm. The criterion requires at least
four fewer successes than at 16, confirmed at the next level.

- **A:** floor effect. At 16, 107 of 142 emitted IDs were distractors. With only
  three initial successes the threshold cannot be reached. Do not infer stability.
- **R:** onset in (32, 64]. At 64, eligible raw coverage fell from 100% to 66.1%.
  Six ambiguous tasks lost required evidence, plus one resume and one forget.
  Clarification alone does not count without both source IDs.
- **B/C/D:** onset in (256, 512]. B first lost two cases at 256. At 512,
  C added seven net successes vs B and D added three vs C. At 1,024,
  C and B tied. D's six extra successes were all resumptions.
- At 512 and 1,024, D vs R had 19 wins / 2 losses and 12 wins / 3 losses.
  D retained the relevant current status in all 13 and 21 missing-evidence
  failures respectively. In those failures the packet included 348 and 567
  same-topic administrative notes in aggregate. The notes displaced useful
  detail. This mechanism is specific to the generated workload.
- At 1,024 D got 6/6 resume and 6/6 ambiguous cases, 2/6 corrections, 1/6
  distractor cases and 0/6 each for switching and forgetting. The failed
  forget tasks lacked valid evidence, with no detected leak of the revoked data.

## End-to-end p95 in milliseconds, nearest rank

| Raw records | A | R | B | C | D |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.30 | 10.15 | 3.18 | 9.67 | 14.45 |
| 32 | 2.40 | 32.62 | 5.82 | 37.76 | 39.29 |
| 64 | 3.08 | 105.23 | 14.83 | 133.12 | 139.62 |
| 128 | 4.10 | 260.28 | 39.75 | 341.99 | 348.74 |
| 256 | 5.59 | 558.42 | 86.87 | 764.47 | 776.19 |
| 512 | 9.56 | 1165.65 | 188.18 | 1608.23 | 1611.40 |
| 1024 | 17.27 | 2442.63 | 387.06 | 3279.03 | 3283.59 |

First p95 above 100 ms: R, C and D at 64, B at 512, A never in range.
D at 512 and 1,024 exceeded the 1.5 × A limits of 14.35 and 25.91 ms.
Single-host local timing includes rebuilding semantic vectors in R, repeated
serialization and tokenization of candidate packets, and SQLite reads for D.
Prior checkpoint write time is separate. This measures the research code.
Repeated whole-packet tokenization inside candidate loops and full map scans
are profiling targets. Timing alone does not isolate their contributions.

## Quality controls and limits

The independent GPT-2 recount matched every input. Peak 2,000. Zero missing
attempts, malformed results, flagged leaks or overflows. All arms received
the same active-source guard. Synthetic controls cannot establish deletion
safety in production. No additional lookups. Local API spend zero.
S1 and S2 differ in their distractor mix. Compare sizes within S2 only.
No interpolation of the exact threshold between sampled levels. Six tasks
per group are descriptive. D uses supplied checkpoint references and a
deterministic reader on structured notes. No inference about natural dialogue.

Next experiment: separate implementation cost from retrieval changes.
First profile incremental token accounting with identical rendered packets.
Then compare relevance ranking within the chosen project on fresh histories
with fixed size and varying distractor density. Preregister before running.

## Audit

Runs SHA-256: 3d110dfdd3861322de1d4dd4e5f7420f5aea7289fdf6db8595b4fdd40f12c223.
From the repository root with the pinned S1 engine and model cache, use
`python -m observatory.s2_audit ROOT MANIFEST` on the retained local outputs.
The cells CSV gives each anonymized task, volume, arm, group and diagnostics.
Group wins/losses compare with the same arm at 16. The _R columns compare
against R at the same size. Coverage counts raw IDs only, excluding derived IDs.
