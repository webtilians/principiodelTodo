# DEV2: query-side field selection only

Replace only the supplied query field/sub-scope in the last BOE control with
a deterministic lexical selector. Document field tags, official dossier links
and dates remain supplied to isolate query interpretation; no write/revision
resolver and no overlap with S1.7B. Fix old 19 queries as regression and 18
new probes with affirmative, negated, mixed, unknown and implicit wording.
A known missing source (null) is different from asking what the user meant
("clarify"). Both arms share the same latest-within-field evidence selector,
one citation at most, two orders. Baseline chooses first field mention.
Guarded variant strips only explicit self-correction via a phrase from a
fixed list; when two field mentions remain, or a required destination ID
is unknown, ask for clarification. No fallback to recency. Accept only if
no additional wrong citation, all ambiguous negative controls are clarified,
and at least 90% of answerable new cases recover the expected evidence.
No LLM service or protected bank. A human annotated the 18 development
questions; same source texts as the preceding run, not independent validation.
