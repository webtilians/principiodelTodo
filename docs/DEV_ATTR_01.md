# DEV-ATTR-01: grounded equipment attribution

## Question

With retrieval held fixed, is a model mentioned in a question sufficient to identify
the equipment in a later repair, or to identify its owner? Can a narrow evidence
gate avoid those transfers without suppressing a supported referent? This is a
synthetic reader diagnostic, not an end-to-end memory or compatibility benchmark.

## Frozen comparison

Two short memory excerpts or fewer, at most 45 whitespace-delimited words per
excerpt, in fixed order. No extra excerpts, network, model calls, production
data or sealed evaluation. Decisions are pairs: (model involved in the current
repair, model explicitly owned by the current user). Missing evidence is None.
Outputting a model never certifies part compatibility.

The topical baseline uses a model named for this repair in the current query
when available; otherwise it takes the first model mention in the excerpts
as the model for both fields. The candidate separates the two relations:
match an explicit, first-person ownership claim from the current user
separately from an explicit repair binding; prefer a current-query repair
binding, abstain on conflicting memory bindings. It uses only these excerpts,
their speaker tags, and the query. A simple Spanish pattern implementation
is a proxy for the decision contract, not a semantic model.

## Frozen labels

Case | Repair | Owner
--- | --- | ---
asked-by-third-party-and-relayed | none | none
both-supported | TR-70 | TR-70
current-query-overrides-repair | VX-22 | TR-70
ownership-only | none | TR-70
repair-only-borrowed | TR-70 | none
question-mentions-model | none | none
negated-owner-and-binding | none | none
third-party-first-person | none | none
conflicting-repairs | none | TR-70
paraphrased-first-person | TR-70 | TR-70
quoted-first-person | none | none
cross-entity-affirmations | VX-22 | TR-70

## Gate and decision

Report whole-case exact pairs, unsupported positive repaired-model and ownership
assertions, and supported fields withheld, each separately. For advancement of
the pattern reader, it must remove unsupported assertions without losing any
supported binding relative to the baseline and have zero misses on cases with
both fields supported. A narrower success only justifies preserving the contract
and testing a reader on independent paraphrases; it does not justify shipping
rules or claiming superiority over RAG. Zero model calls and no changes to core.
