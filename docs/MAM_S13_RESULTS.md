# MAM-S1.3 | Paired reference resolution on synthetic evidence

[Preregistration](https://github.com/webtilians/principiodelTodo/blob/8e2429438499a4a942bfbd60765edcf52ca835b1/docs/MAM_S13_PROTOCOL.md)
· [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50038865089)
· [Validation](https://github.com/webtilians/principiodelTodo/actions/runs/50038929081)

**Reject under the frozen rule.** Commit 8aa3bb8a0203b0720d8bc264ae5d7f2bc9c53a97
passed 14 tests. Manifest b564e5fd2567065c031bc2bbf95ef48a8463239fb66f7987a7b51ea80deeb5ac
matched. No DEV, real memories or production changes.

| Condition | Raw Luna | Literal only | Luna with quote check | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Initial ambiguity | 24 | 24 | 24 | 4462 | 10.798 |
| Repeat, no update | 24 | 24 | 24 | 4774 | 10.808 |
| Irrelevant venue mention | 24 | 0 | 24 | 4996 | 9.513 |
| First venue clarification | 21 | 24 | 21 | 5067 | 10.191 |
| Second venue clarification | 21 | 24 | 21 | 5071 | 10.057 |
| Contradictory claims | 24 | 24 | 24 | 5244 | 9.527 |

Counts are correct presentations out of 24 per condition. Twelve underlying
scenarios are each shown twice. Timing is wall time per batch with two
workers and includes inference only. Total 29,614 tokens across 144 calls.

| Reader | Resolved /48 | Correct pending /96 | Correct flips /24 | Order changes | Misses | Damage | Perfect /12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 42 | 96 | 21 | 2 | 6 | 0 | 10 |
| Literal | 48 | 72 | 24 | 0 | 0 | 24 | 0 |
| Checked | 42 | 96 | 21 | 2 | 6 | 0 | 10 |

All initial predictions were pending. Reviews generated 42 new correct
links, no repairs of prior false links and no new false commitments.
All 42 proposals had valid literal evidence. The check blocked nothing
and its incremental value remains unproven. Two independent retirements
per presentation and five rebuilds per retirement showed no ledger drift.
The independent preference is protected by construction. Misses mean a
known detail remained visible pending review. Damage counts wrongful
detail retirements. Logical visibility does not demonstrate physical erasure.

## Post-hoc inspection

All six errors were abstentions. In zero-based scenario 4 (craft fairs,
dogs) both venue clarifications failed with reversed candidate order only.
In scenario 10 (rehearsals, postponement) both failed in both orders.
All six occurred with "The venue for the observation was ...": 10/16
correct versus 16/16 for each alternative. Wording and scenario co-vary.
These observations do not identify a causal template or order effect.

Next preregister a full crossing of every wording with every new scenario
and candidate order. Add unresolved shared venues. Keep ambiguity failures
separate from missed clarifications. Do not retry these cases as confirmation.
