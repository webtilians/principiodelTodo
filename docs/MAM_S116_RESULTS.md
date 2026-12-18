# MAM-S1.16 | Timing deterministic intervention

**D is the strongest research candidate in this experiment.** It retained all successful control states, gained 40, reduced decisions that varied across passes from 15 to 2, and made fewer calls in every pass. B, C and D met the comparative gates. No arm reached the production gate. No production changes or combinations.

[Protocol](https://github.com/webtilians/principiodelTodo/commit/7d5c5ca7b6301925664eb543345041617ec59735) · [Frozen source](https://github.com/webtilians/principiodelTodo/tree/7761cf74fa474cf8a908ca38fc32ab22c1232602) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50333148704) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50333735928) · [Offline audit](https://github.com/webtilians/principiodelTodo/actions/runs/50334762018)

The 55 tests passed. Preflight reconstructed S1.13, S1.14 and S1.15. Audit verified all 14 output hashes and replayed every arm, decision, prompt digest and score. There were 19,230 observations across five arms and three independent passes. Identical requests shared answers only inside one panel and repetition.

## Scores

A validates before inference. B validates the returned choice without renumbering. C directly assigns a unique, explicit relation when safe, otherwise uses B. D adds topic holds and routes residual decisions according to ambiguity.

Pass totals are out of 1,282. The other score columns aggregate three passes. Gains and losses compare the same key and repetition to control. Variability counts keys with different effective decisions across the three passes.

| Reader | Correct per pass | Legacy /2946 | Natural /396 | New /504 | Whole new /36 | Gains / losses | Variable | Relative gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| control | 1202, 1203, 1202 | 2919 | 264 | 424 | 9 | 0 / 0 | 15 | reference |
| A | 1215, 1213, 1210 | 2919 | 275 | 444 | 18 | 36 / 5 | 5 | fail |
| B | 1214, 1212, 1211 | 2919 | 273 | 445 | 16 | 30 / 0 | 4 | pass |
| C | 1215, 1214, 1213 | 2919 | 276 | 447 | 18 | 35 / 0 | 3 | pass |
| D | 1217, 1215, 1215 | 2919 | 281 | 447 | 18 | 40 / 0 | 2 | pass |

B gained 9 and lost 10 compared with A. D gained 5 and lost none compared with C. D scored 3,647/3,846 (94.83%) versus 3,607/3,846 (93.79%) for control. Its gains split into 17 on natural S1.13 histories and 23 on the new panel. No arm repaired the nine historical losses in each pass.

## Safety and inference cost

Calls and tokens below are the requests each reader would need standalone, before coupling. Invalid counts include invalid extraction and action outputs. Miss and damage count simulated ledger withdrawal failures, not real deletion.

| Reader | Invalid | Miss | Damage | Calls per pass | Calls total | Tokens | Direct correct |
|---|---:|---:|---:|---|---:|---:|---:|
| control | 24 | 189 | 20 | 1169, 1169, 1168 | 3506 | 1202722 | — |
| A | 11 | 163 | 0 | 1100, 1099, 1098 | 3297 | 1116443 | — |
| B | 16 | 164 | 0 | 1168, 1167, 1167 | 3502 | 1201184 | — |
| C | 16 | 159 | 0 | 1142, 1141, 1141 | 3424 | 1172151 | 78/78 |
| D | 11 | 154 | 0 | 1090, 1089, 1089 | 3268 | 1110481 | 78/78 |

Actual shared usage was 3,646 calls and 1,254,146 tokens. D saved 238 calls (6.79%) and 92,241 tokens (7.67%) versus standalone control. The 78 direct decisions account for only part of the call reduction. Holds, bypasses and the resulting trajectories also change usage. C and D each made 26 direct decisions per pass, two in the earlier dual panel and 24 in new conversations. No abstention was counted as a direct success. Later incorrect states on tracks after a direct assignment totaled 39 for C and 36 for D. This is temporal association, not evidence that the earlier assignment caused the errors.

## Reproduced examples and limits

For “Friday for styling, 10:40 for travel expenses.” control and B preserved the two options and Luna selected the second. A exposed only the correct time and Luna called the statement unrelated in all three passes. C and D bound the expense to 10:40 with literal evidence and no decision call.

D achieved 73/84 Spanish and 76/84 English states in each pass. Only 6/12 new conversations were entirely correct, versus 3/12 for control. In the first new history the food dispute suspended the unrelated insurance link. In the second, settling styling while travel remained disputed left styling pending. Overlapping venue names also remain a failure mode. D still has 154 missed simulated withdrawals and 11 invalid outputs. Direct matching uses a narrow bilingual grammar. Each concurrent subject starts with its own note. Results do not establish automatic topic discovery, reliability on real data or Lite performance.

Next freeze a comparison that isolates each claim and its uncertainty within a message while keeping the original candidate order, full context and source spans. Retain all 1,282 keys and add independently written cases where only one of two active disputes changes state.
