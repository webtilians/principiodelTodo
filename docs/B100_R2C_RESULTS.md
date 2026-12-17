# R2-C and indexed follow-up | 2026-12-16

Strict gate failed in both experiments. [Original and C](https://github.com/webtilians/principiodelTodo/actions/runs/49816528975), [character audit](https://github.com/webtilians/principiodelTodo/actions/runs/49816707694), [indexed C.1](https://github.com/webtilians/principiodelTodo/actions/runs/49816977716).

Five fresh plans per profile per arm. Synthetic scores count incomplete target spans / damaged protected clauses across repetitions. DEV counts missed / additional linked sources for the first request only. No official benchmark score.

| Probe | Raw B | C verbatim | C.1 indexed |
|---|---|---|---|
| Residence | 0 / 10 | 0 / 5 | 0 / 0 |
| Music | 0 / 13 | 0 / 0 | 0 / 0 |
| Volunteering | 5 / 10 | 5 / 10 | 0 / 0 |
| DEV 0044 | 0 / 9 | 0 / 0 | 0 / 20 |
| DEV 0018 | 0 / 206 | 5 invalid, unscored | 0 / 0 |

C.1 had one edit set in every profile except 0044 (three sets, 8/8/0/2/2 extra sources). Do not select by profile. C rejected 0018 with ValueError, original logs insufficient to localize. The initial substring metric missed partial erasure in volunteering, superseded by the stricter character audit. C.1 changes segmentation, prompt and batch size together, so no single cause is established.

Synthetic denominators are 60 target and 90 protected occurrences including repeats. The synthetic author and planners used the same model family. Only B and C were frozen before generation. C.1 used consumed inputs. No proof of semantic non-reconstruction, product integration or held-out confirmation. The comparator was raw B because the 0031 filter lacks general request coverage. No 0031 rules used. Total reported usage across both experiments including generation and invalid plans was 163 calls, 213310 input and 5216 output tokens. No retries. 143 targeted local tests passed. Next isolate category scope and batch sensitivity without a per-profile switch.
