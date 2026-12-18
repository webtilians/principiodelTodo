# MAM-S1.15 | Association validation results

**No validated arm qualified.** Retain the research control. No combination or production changes. The workflow completed and the replay verified the measurements, including all failed gates.

[Protocol](https://github.com/webtilians/principiodelTodo/commit/09b99979c4be1e05c5809846a0597ae534cf5bf8) · [Pinned code](https://github.com/webtilians/principiodelTodo/tree/734a5d846a12a35e9d1b4965bb8a2ef3f33e4611) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50329740526) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50330058116) · [Audit and traces](https://github.com/webtilians/principiodelTodo/actions/runs/50331044870)

51 tests passed. Preflight reproduced the S1.13 archives and all three S1.14 rejections. Three independent passes per arm, 1,114 keys each, 26,736 scored observations. Byte-identical prompts with the same cap and occurrence shared answers within a panel and pass. 3,293 live calls and 1,129,859 tokens. Changed prompts can still change model behavior. Replay reconstructed all eight arms and compared matched decisions.

## Matched outcomes

A protects complete names, B resolves antecedents, C recovers incomplete extraction. V is the new validator. Scores per pass are out of 1,114. Historical and natural columns sum over 2,946 and 396 observations respectively. Gains and losses compare the same key and pass to control. Variable keys count decisions that changed across passes. Invalid includes extraction and action errors. Miss and damage refer to simulated withdrawals.

| Reader | Correct per pass | Historical | Natural | Gained | Lost | Variable | Invalid | Miss | Damage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1057, 1061, 1063 | 2919 | 262 | 0 | 0 | 17 | 20 | 104 | 20 |
| A | 1066, 1070, 1072 | 2919 | 289 | 27 | 0 | 12 | 29 | 77 | 3 |
| B | 1064, 1071, 1071 | 2919 | 287 | 25 | 0 | 15 | 17 | 79 | 21 |
| C | 1069, 1073, 1075 | 2946 | 271 | 36 | 0 | 17 | 14 | 113 | 20 |
| V | 1059, 1064, 1066 | 2919 | 270 | 11 | 3 | 11 | 11 | 99 | 0 |
| VA | 1075, 1075, 1077 | 2919 | 308 | 59 | 13 | 16 | 20 | 51 | 10 |
| VB | 1066, 1074, 1074 | 2919 | 295 | 36 | 3 | 9 | 9 | 74 | 0 |
| VC | 1071, 1076, 1078 | 2946 | 279 | 47 | 3 | 11 | 5 | 108 | 0 |

| Reader | Gains / losses vs V | Gains / losses vs corresponding original |
|---|---:|---:|
| VA | 48 / 10 | 32 / 13 |
| VB | 25 / 0 | 11 / 3 |
| VC | 36 / 0 | 11 / 3 |

## Failure analysis

- All validated arms lost studio track 1 turn 1 in every pass. In “Friday for styling, 10:40 for travel expenses.” the original two options yielded target:2. V retained the correct time and removed Friday, then Luna called the message unrelated. A valid candidate was available but the assignment was missed. One repeated regression accounts for three losses each in V, VB and VC.
- VA had the most natural-language successes. During passes two and three the first competing styling claim in studio was classified as unrelated and the old link survived for five incorrect turns per pass. VA retained ten simulated collateral losses. It also exceeded control invalidity on the first pass.
- VB showed the fewest variable decisions and zero collateral losses. It improved single-track pronoun turns from 0/24 to 14/24. It did not resolve the final taller pronoun. Rejecting a truncated antecedent can leave the answer pending.
- VC recovered all 982 historical checks on each pass. It still missed 108 simulated withdrawals against 104 for control. In particular the final mercado reference remained unresolved. Recovered initial states expose downstream errors previously excluded by extraction rejection.

## Limits and next comparison

The validator checks exact spans against a full-name reader and rederives inherited sources. Property scope uses a limited bilingual vocabulary and clause boundaries. Unknown subjects can pass through. These synthetic conversations have been used for development. Do not infer production accuracy or physical deletion safety.

Freeze a comparison retaining the original candidate order and marking incompatible options internally, then validate the selected relation before applying it. Compare that with giving Luna the relevant clause plus its original context. Retain all 1,114 keys and add independently worded multi-property minimal pairs. Do not auto-accept a sole candidate.
