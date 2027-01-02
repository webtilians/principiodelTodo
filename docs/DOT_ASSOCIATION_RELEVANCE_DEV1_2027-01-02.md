# DOT association relevance DEV1 | 2027-01-02

New protocol, not an amendment to the frozen December pilot. Do not change
the stored associations or the deployed recall path. No personal data, IDs,
real chats, API calls or model costs in this branch.

## Question
Does query-conditioned selection of one-hop association evidence prevent a
badly ranked anchor from consuming one of the three linked slots, while
preserving useful indirect evidence? A correct association can still be
irrelevant to the present query. This is a retrieval question, not a judgment
of whether either memory is true.

## Arms
- R: current AgentMemory.recall with links off, expanding the normal retrieval
  limit under the common budget. Local store ranker (hash/lexical), not a claim
  against a stronger semantic model.
- A: unchanged _joined, most recent links first, original selected memories.
- B: candidate query-evidence ordering. For each in-scope, active, one-hop
  candidate, score overlap of normalized non-stopword query tokens with the
  anchor. Weight by inverse frequency across the scope. Candidate content and
  rationale overlap break ties. If any anchor has positive support, retain
  only positively supported anchors; otherwise fall back to A (including empty
  or paraphrased queries). Select at most 3 distinct candidates. No recursive
  traversal, no mutation or new link. This is a deliberately cheap heuristic,
  not a semantic verifier. Retrieving the base evidence is unchanged.

## Measurements
Run an explicit controlled-anchor unit matrix, then an actual AgentMemory
SQLite recall fixture per domain: mixed-topic, causal evidence with no query
words, paraphrase/fallback, same-topic multiple relations, contradictory
sources, no relevant association, duplicate / absent endpoints. Use fictitious
texts. Distinguish controlled anchors from natural default ranking. No tuning
on the evaluation fixtures after observing outcomes; failures are reported.
For R, A and B use identical indexed memories and query, original normal
limit, and the same cap per question (derived from the complete A packet).
Count PRETOKEN (adaptive_context's regex, lower bound and not model tokens).
Keep whole memory lines and association reasons; if a candidate does not fit,
skip it, not a partial source. For R expand limit while whole output fits;
record packet cost and evidence IDs. Base-only and A must agree on original
selection. Track complete required sets, gold ID coverage, irrelevant linked
IDs, false suppression and realized pretoken counts. For a meaningful result
we need B to reduce irrelevant additions without losing required evidence
relative to A and improve complete-answer evidence versus R. Any loss of a
critical required ID or scope/forgetting/duplication violation blocks promotion.
No answer-level or Q/U pilot score from these fixtures. Independently authored
sealed test questions and read-only active edge inventory plus a real semantic
baseline are required before promotion, even if DEV passes.

## Next decision
If B loses required evidence, don't enable it in production: inspect
paraphrase, implicit reference and relation ambiguity separately. If B reduces
noise without losses, use a frozen independent corpus and semantic RAG at
matched budget. If both fail, retain A and investigate anchor/edge relevance
rather than generating more links. December pilot stays closed; no server
change or automatic association generation. No files outside the branch
are modified.
