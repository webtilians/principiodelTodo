# DOT association relevance DEV2 — results (2027-01-02)

Protocol: [DEV2](DOT_ASSOCIATION_RELEVANCE_DEV2_2027-01-02.md).
Tested head `2a5434cfd7ba49167c925250f721be94a69e8ce7`, [run 53321256032](https://github.com/webtilians/principiodelTodo/actions/runs/53321256032).
Seven new fictional retrieval questions, not a held-out independent confirmation.
The actual local semantic model potion-multilingual-128M was loaded at revision
`73908c3438cf03b6a01bcb9611d62b23d0726f08`, int8; the prior 404 was not a model measurement.

| Semantic arm | Required IDs /18 | Complete /7 | Linked non-required additions | PRETOKEN cost |
|---|---:|---:|---:|---:|
| R flat, same ceiling | 17 | 6 | 0* | 8207 |
| A current expansion | 18 | 7 | 19 | 8343 |
| B lexical veto | 18 | 7 | 8 | 7473 |
| C soft reservation | 18 | 7 | 19 | 8321 |
| D semantic edge ranking | 18 | 7 | 17 | 8161 |

[Semantic job](https://github.com/webtilians/principiodelTodo/actions/runs/53321256032/job/165130359848): 4 passed;
the only incomplete flat result was the dense case. No required-ID loss relative
to A in these seven cases. B still fails the separate mixed-paraphrase regression.
C restores the regression, but has the same number of non-required linked
additions as A here. D reduces 19 to 17, with no gain in coverage over A.

| Hash dedicated job | Required IDs /18 | Complete /7 | Linked non-required additions | PRETOKEN cost |
|---|---:|---:|---:|---:|
| R | 16 | 6 | 0* | 7023 |
| A | 15 | 5 | 18 | 7718 |
| B | 17 | 6 | 11 | 7341 |
| C | 17 | 6 | 15 | 7646 |

[Hash job](https://github.com/webtilians/principiodelTodo/actions/runs/53321256032/job/165130359537):
3 passed, 1 skipped (semantic arm).
The initial run 53321171157 and the hash pass inside the semantic job have
the same evidence and linked-addition counts, but different realized PRETOKEN
costs; do not treat cost values as exact reproducible model token counts or
infer a cause without measuring it.

*R has no linked additions by definition, not necessarily zero irrelevant
content. Each case has a common maximum budget, not identical realized
consumption. This assesses retrieved evidence, not generated answers.
No independent population sample, real-user corpus or production evaluation.

## Decision: no promotion
B remains unsafe on the paraphrase control; C regains evidence at the
expense of selectivity; D is weak exploratory evidence, not a validated
improvement. No changes to production code, existing edges or the ended pilot.
No paid model API.

## Next diagnostic controls (not confirmation)
- Distinguish rank exclusion from budget exclusion: after a high-ranked
  record is too large, test a shorter subsequent candidate rather than hiding
  the failure under ranking.
- Compare neutral/empty rationale versus original rationale with fixed texts;
  measure whether relevance comes from endpoint contents or the rationale.
- Fictional temporal case: invitation, observed outing with no companion
  recorded, later explicit confirmation, historical cut before confirmation,
  different person's outing. Recover the evidence and distinguish proposal,
  observed event and confirmed attendance; never treat an edge hypothesis as
  proof or backdate an association. Assess response provenance and abstention,
  not just retrieval, with total irrelevant context and cost.
- Before a promotion decision, obtain a read-only authoritative active-edge
  export for Q/U audit and a separately authored frozen confirmation set.
