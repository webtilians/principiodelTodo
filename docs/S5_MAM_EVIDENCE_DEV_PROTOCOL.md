# DEV crossover: S5-style retrieval with or without a MAM evidence check

This branch is independent of S5, MAM DEV2 and AMS. Its first experiment
uses two fictitious projects and 20 Spanish requests at fixed publication
cutoffs, replayed in both row orders. Write this protocol and the complete
fixture before implementing or scoring. No protected banks or live calls.

One evidence-only decision per request: answer with up to two exact record
IDs, report a known field with no available evidence, ask for clarification,
or show both incompatible claims. All arms have the same maximum of 320
UTF-8 bytes for rendered ID/body rows. The supplied project, cutoff, source
field and declared links are controlled metadata; never supply intent labels to
the running selector. No production, external model, token count or benchmark gain.

Compare P-style reciprocal cosine/recency (Hash128, k=60), H-style preferring
visible linked records before that same ranking, and H plus a read boundary
that identifies one field from the user wording, checks project/date/field,
recognizes a revision only with its exact same-field visible target, and
preserves concurrent conflicting claims. H here is only a local proxy for
resolved-project retrieval, not full S5, MCP or its 2,000-token harness.
Unresolved project asks for clarification in all arms. Guarded lexical field
mapping is deliberately limited to explicit words and explicit negation;
implicit and ambiguous requests are included, and evidence is never inferred
from silence. No reranking based on gold labels.

Accept only if there are zero citations to the wrong field for resolved
requests, no losses among baseline-exact cells, and at least 80% of all
cells exactly reproduce the expected decision and evidence. Report pooled and
per stratum counts; paired orders are not independent.
