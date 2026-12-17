# R2-C.2 | Semantic scope and batch sensitivity | 2026-12-16

Shadow only. [Initial run](https://github.com/webtilians/principiodelTodo/actions/runs/49820317876) and [control and reserve](https://github.com/webtilians/principiodelTodo/actions/runs/49820589149). Reproduce with the pinned benchmark from the workflow and python -m scripts.bemula100_r2c_scope K for K in 0,2,3,4,5. The current workflow matrix only reruns slots 4 and 5.

First request per profile, five independent calls per batch across five plans per arm, alternating arm order. Base is C.1. Scope adds an entailment and qualifier check. Numbers are **missed linked sources / selected unlinked sources / distinct plans** over five trials. A hit on any clause counts as a source hit. Unlinked does not establish semantic irrelevance. No production deletion or official score.

| Profile | Sources | Linked per trial | Base 40 | Scope 40 | Base 20 | Scope 20 |
|---|---:|---:|---|---|---|---|
| 0044 (diagnostic) | 98 | 4 | 0/58/3 | 0/0/1 | 0/0/1 | 0/0/1 |
| 0003 | 54 | 8 | 8/13/3 | 5/49/3 | — | — |
| 0057 | 70 | 1 | 0/4/2 | 0/0/1 | — | — |
| 0054 (control) | 116 | 0 | 0/37/4 | 0/58/3 | — | — |
| 0038 | 110 | 4 | 0/0/1 | 0/0/1 | — | — |

Slot 4 initially stopped before inference because the loader required a positive link. The follow-up retained it explicitly as a zero-link control and added the next slot. All four new slots are now consumed. Across those slots at batch 40, missed links fell from 8 to 5 of 65 while extra selections rose from 54 to 107 of 1685. Excluding the control, extras rose from 17 to 49. Repetitions are correlated. Total 70 plans, 180 API calls, 397490 input and 2751 output tokens.

**Reject promotion.** The 0044 result alone would be misleading. Either change eliminated discrepancies there in this run, but base40 itself changed from 20 extras in the earlier run to 58. Batch 20 remains untested on the new slots. Inspect discordant clauses independently against request meaning before using link mismatches to tune selection. Keep the same policy for all profiles.
