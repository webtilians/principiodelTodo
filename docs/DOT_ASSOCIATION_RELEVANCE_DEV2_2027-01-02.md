# DOT association relevance DEV2 | 2027-01-02

New development round, not confirmation of DEV1 and not a change to the
December pilot. DEV1 natural top-k tests: R 9/12 required IDs, 3/6 complete;
A 10/12, 4/6, 17 non-required links; B 12/12, 6/6, 9 non-required links.
But a controlled mixed paraphrase can lose essential evidence, so B is blocked
from promotion. Focused CI run 53320890483.

## Question
Can we avoid a literal-keyword veto yet prioritize relevant edges? Compare
two distinct arms in addition to frozen R/A/B, on fresh synthetic cases
and on the production-family local semantic model if available:
- C (soft): B's positively supported order, retaining the legacy order for
  unmatched anchors. Reserve a single slot for the first unmatched anchor
  candidate when both kinds exist (most >= 2). No keyword veto; fill up to
  the cap. A deliberate trade-off: may add noise or displace useful evidence.
- D (semantic): no keyword veto, rank one-hop alternatives by proximity of
  anchor + rationale + target concatenated to the query; choose the first
  distinct targets. Use the same MeaningRanker as the base retrieval.
  No model available means D unmeasured, not silently use hash and call it
  semantic. Join rationale is data, never a proof or instruction.

## Data and budget
Fresh fictional cases (not DEV1 in disguise): repair logs, temporary booking vs
confirmed booking, cross-language/indirect source, same word different entity,
conflict of two authors, genuinely irrelevant link, dense multiple edges.
One direct DEV1 mixed-paraphrase regression only, reported separately.
Test normal recall with >150 active records and identical snapshot, no explicit
artificial limit. Base selection stays intact in all arms. Same complete A
packet PRETOKEN cap per query and per ranker, whole memory plus reason only;
R expands flat selection under cap. Report coverage/complete required ID sets,
non-required additions, cost and losses per case and arm. Record model revision
38ebd7f10f71e67fa8db898290f92b82e9cfff2a for potion-multilingual-128M, local
int8 quantization and dependencies if available, no API or user corpus.
Hash/local and semantic results separate, not averaged. Same disclosure as
DEV1: evidence availability is not an answer score, lower-bound PRETOKEN is
not exact model token counts, synthetic authored data is not independent.

## Decision
No promotion if any required source in A is lost or scope/forgetting/duplicate
invariant fails, or if improvement over R not shown. If C restores only by
increasing noise, keep it diagnostic. If D reduces noise but loses sources
stop and inspect why; if D improves both, require a separately authored,
frozen dataset and active-edge export with Q/U review before changing
product. Report all results, including failures. No changes to production,
stored memories or associations, no new model services or costs.

## Execution erratum, before any semantic result
The evaluation metadata named revision 38ebd7f10f71e67fa8db898290f92b82e9cfff2a, but the Hub returned 404 before loading any vectors (run 53321171157). Use the actual public repository commit 73908c3438cf03b6a01bcb9611d62b23d0726f08 ([commit](https://huggingface.co/minishlab/potion-multilingual-128M/commit/73908c3438cf03b6a01bcb9611d62b23d0726f08)). No fixture, threshold, arm, metric, cap or hash result was changed. No semantic result exists for the failed fetch.
