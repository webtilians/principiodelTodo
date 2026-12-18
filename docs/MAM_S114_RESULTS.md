# MAM-S1.14 | Paired reader experiments

**No variant qualified for integration.** All improved the score on each pass. Each breached a predeclared safety or retention gate. No combined run, production edit or deployment.

[Protocol](https://github.com/webtilians/principiodelTodo/commit/55c9e06e9f025f8e39d6d283feb75274a81b9067) · [Frozen source](https://github.com/webtilians/principiodelTodo/tree/9806b27e23e02db14bdf41ac4775c49c69bf1eaf) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50173333558) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50173451810) · [Offline audit](https://github.com/webtilians/principiodelTodo/actions/runs/50328388355) · [Failure traces](https://github.com/webtilians/principiodelTodo/actions/runs/50328624438)

46 tests passed. Replaying all 39 archived S1.13 outputs reproduced 1062, 1061 and 1067 correct with 17 variable keys. Default behavior is retained through optional hooks in the research harness. The fresh control differs from the archives, so deltas use the same-pass control. All four policies received identical answers for identical requests within the same panel and pass, keyed by prompt, cap and occurrence. No answers were shared across passes. Changed requests still carry model variability. There were 13,368 scored observations, 3,238 model calls and 1,109,301 tokens. The audit reconstructed all outputs and verified all deltas offline.

| Reader | Historical /982 per pass | Natural /132 per pass | Total /1114 per pass | Gains | Lost correct | Variable keys |
|---|---|---|---|---:|---:|---:|
| Control | 973, 982, 973 | 89, 88, 90 | 1062, 1070, 1063 | — | — | 14 |
| A whole names | 973, 982, 973 | 99, 99, 100 | 1072, 1081, 1073 | 32 | 1 | 14 |
| B antecedents | 973, 982, 973 | 99, 98, 98 | 1072, 1080, 1071 | 28 | 0 | 12 |
| C extraction | 982, 982, 982 | 92, 91, 93 | 1074, 1073, 1075 | 27 | 0 | 6 |

Gains and losses count matched observations over three passes. Variable keys count distinct states whose effective decision changed. Versus the archived passes, the fresh control gained 0, 11, 0 and lost 0, 2, 4. The archived and fresh control are separate comparators.

| Reader | Invalid actions or extractions | Missed withdrawals | Collateral losses |
|---|---|---|---|
| Control | 7, 6, 6 | 36, 37, 35 | 6, 4, 6 |
| A | 9, 8, 8 | 26, 26, 25 | 1, 1, 2 |
| B | 5, 4, 5 | 26, 27, 27 | 7, 5, 7 |
| C | 5, 5, 4 | 39, 40, 38 | 7, 4, 6 |

## Why each failed

- **A** matched Room Six West correctly, yet in the third pass the styling agreement overwrote the separate travel-expense link to Studio Eight (studio, track 1, turn 7). Invalid actions also increased by two per pass. The newly recovered active links exposed later model selections of nonexistent options.
- **B** preserved the preceding source but that source itself was truncated. In taller turn 7, “ese” inherited Luz de Mar instead of Luz de Mar Sur on all three passes. This caused one additional simulated collateral loss per pass.
- **C** repaired the historical extraction gap and made the first three mercado states correct on every pass. The baseline rejected the initial extraction, so its later states never entered the simulated ledger. After recovery the next three states missed withdrawal checks each time. In pass one La Plaza Nueva was linked to La Plaza. The exposure difference matters, but the frozen protocol disallows the increase.

## Next controlled comparison

Require a target to match both the full entity and the tracked property before accepting a switch. Reject truncated antecedents and validate option membership before updating an existing link. Compare recovery with both unconditional and conditional ledger metrics, keeping every existing gate. These are synthetic data and simulated deletions. The results cannot establish production performance.
