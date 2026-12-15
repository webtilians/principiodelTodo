# DEV2-R: explicit Spanish correction candidates

Protocol before execution. Add a non-authoritative stage for an isolated
“donde dice … debe decir …” pair. Require two exact, non-identical spans
and preserve their original offsets. Accept simple BOE page headers and
quoted or unquoted values. Refuse missing/repeated markers, unmatched quotes,
unscoped quoted dialogue around the whole statement, questions, proposals
and clearly conditional values. Do not construct a Claim, effective date,
authority, source binding or memory write. This is intentionally opt-in and
does not replace R, reopen H/J or claim recognition of informal conflict.

Replay the four original public examples (include the full markers in
the first one) and two additional official extracts selected before the
run: BOE-A-2024-26859 and BOE-A-2024-10026. Compare against the frozen
R/DEV1b behavior, and use independent synthetic negatives for over-promotion.
A pass needs exact round-tripping of both spans for all six, no candidates
for the negative fixtures, and no authority or state emitted by the API.
These six are small fixed controls; not a natural-language benchmark.

## Local result

The candidate extractor returned both exact spans for all six official
excerpts (four revisited plus two fresh). It abstained on all 17 constructed
negatives, including the four unresolved informal clashes. The API returns
only spans, not a Claim or inferred date; this does not assert that a linked
current value has changed. 156 focused tests passed. Next bind exact evidence
to a verified scope, predecessor and time or ask/abstain; test implicit
contradiction as a different extraction problem.
