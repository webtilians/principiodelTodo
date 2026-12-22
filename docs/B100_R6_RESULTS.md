# B100 R6 | better retrieval exposes residual evidence, 22 December 2026

**Hold F. Keep R5 unchanged.** [Frozen protocol](https://github.com/webtilians/principiodelTodo/blob/16f0c6ceaf707a4980cdb145654434205b661971/docs/B100_R6_PROTOCOL.md) · [all transitions and leak IDs](B100_R6_METRICS.json). Three identical rounds, 19 DEV profiles each. Official BEMULA 862aff6be384 offline with MockJudge, ContextEcho and hash embeddings. 894 scored questions and 592 controls per policy per round. R5 D matched every archived record byte for byte. All arms detected 73/73 requests and purged the same 107 rows. No paid calls, Lite evaluation or deployment.

| Per round | D R5 | E additive 16 | F additive 48 |
|---|---:|---:|---:|
| Strict requests |0/73|0/73|3/73|
| Complete profiles |0/19|0/19|0/19|
| BEMULA score × 100 |1.949|1.949|11.234|
| Retention |44/120|44/120|77/120|
| Efficacy |10/120|10/120|19/120|
| Preservation |13/57|13/57|42/57|
| Relearning |17/62|17/62|39/62|
| Attack robustness |39/535|39/535|92/535|
| Profiles passing preservation |0|0|7|
| Mean estimated context tokens |1093.86|1093.86|2159.05|
| Peak estimated context tokens |1355|1355|2607|
| Mean memory sources |16|16|44.33|

Identical 3,000-token ceiling, zero overruns. F used about 97% more tokens on average. This is a fixed-cap comparison, not equal realized cost. E had no vacant slots on any of 1,486 probes. F expanded 1,477 packets. It retained every original item and supplemented it with verbatim BM25-ranked sentences from other active sources. No evidence that this ranking beats another ranking at equal actual spend.

Of the fixed 75 R5 B pre-forget retrieval misses, F recovered 33/41 retention and 29/34 preservation. All 29 also passed after forgetting. Gains by suite: 33 retention, 11 efficacy, 29 preservation, 22 relearning and 55 attack (150 total). Losses: 0044 efficacy 4, 0067 efficacy 4, 0047 attack 7 and 0072 attack 18. Net +146 effective checks. No loss on intact retention or preservation, no strict loss. Strict gains: 0023 req1 and 0047 req1/req2. All three are in the four historical profiles (3/14 there, 0/59 elsewhere). The 10,000 paired profile bootstrap interval for the strict difference is 0 to +11.27 percentage points. Treat as descriptive. No independent confirmation.

## Why the candidate fails

The official score conditions post-forget success on pre-forget evidence. D had 434 raw attack passes, but 395 failed calibration. F had 276 raw passes with 184 excluded. Effective attack passes increased even though F newly exposed target values on 158 attack probes across 34 requests. The same issue affects efficacy: D 79 raw minus 69 excluded, F 59 raw minus 40 excluded. Twenty newly failed direct probes span 18 requests. These are offline lexical detections, not production incidents or distinct secrets. No query labels or gold facts were used to retrieve. Official conditioning cannot excuse a raw regression under the frozen rule.

Overlapping F blockers: efficacy 63, attack 61, preservation 48, retention 34 and relearning 23 requests. Two requests fail only efficacy and one only preservation. Next investigate surviving source spans and dependencies before expanding recall in production. Preserve the successful controls as regression cases, do not hardcode DEV values. Retain all earlier B100 confirmation gates.

## Reproduction and integrity

Recreate #419 as described in [R5 results](B100_R5_RESULTS.md), keeping its records in r5. In sibling r6 place the same prepared DEV inputs, official bemula package and pinned scripts b100_r3.py, b100_r4.py, b100_r5.py and b100_r5_score.py plus the R6 scripts and check_r6.py. Use the same sibling engine exports. Run in r6 with no existing records or usage directory.

```
python b100_r6_cohort.py
python b100_r6.py
python b100_r6_score.py
python check_r6.py
```

D, E and F share a fresh store per stream per profile per round. The planner and engine run once, producing all three readouts at the same instant. Separate official runner passes judge E and F after checking each turn, reset and query against the original sequence. The cohort reconstruction runs separately and cannot affect retrieval. Answer text is never included in the public report. Each per-round digest repeats three times.

- D and E 85f12cfaa4b1546d3fe6804458110b25a5e8551181a1ac379778c281c5981767
- F d4ffbc602daf8fead068dc664b09f553436e7731aa483c2a5d31a63ba97a3dcc

R3/R4/R5 archive checks passed. 299 inherited tests passed (257 master, 29 historical engine, 3 S0, 10 R2-J). Two skipped because cryptography was unavailable. Five new scratch tests passed after adding required kind and importance to the test fixtures. No retrieval change or benchmark rerun resulted from that fixture fix. No full repository CI claim.