# DEV2: query-side round selection without a supplied round label

Use only the 11 previously pinned clauses from one Maspalomas docket. Questions are
new synthetic Spanish phrasing, not real requests or labels from external annotators.
The docket, field and visibility cutoff stay supplied. No write-time extraction.

Freeze the question bank and this protocol before the first score. Compare four
arms on the exact same visible material, in forward and reverse order: a newest
field control; a literal round-word resolver; a conservative span-guarded resolver;
and an oracle for the round (ceiling). Score complete answer and exact source IDs,
wrong-round or unrequested-scope references, and abstention, also by case group.
In particular, seeing both round words is not permission to answer with both.
Comparison requires explicit scope and intent; otherwise prefer a clarification
to assigning a round. A selected round with no visible evidence says unknown.
Counts are repeated order checks, not independent samples. Two sources maximum.

Acceptance for further development only: no wrong-round references, nonzero
coverage in explicit AND implicit groups, and exact accuracy at least as high as
the literal baseline in each group. Otherwise retain just the observed trade-off;
do not change labels or retune thresholds against this bank. Even if it passes,
test separate documents and independent question authors before any promotion.
