# DEV-PROV-02: preserve source observations without separate recall hits

## Question

Can a writer preserve which capture app supplied each source, without making
identical content fill two retrieval slots? DEV-PROV-01 exposed one lost or
mixed pair on identical writes. This is a storage and reader-interface test,
not a semantic authorship classifier.

## Frozen protocol

Each case starts with a fresh fixture database. Compare current AgentMemory
with a test-only SQLite subclass and a separate experimental projection of
its metadata. Keep the same writer API, normalization, real SQLite search,
two ranked hits, and canonical record ID semantics. Existing readers and
production JSON are not changed. Observations cap at four unique
(app, source) pairs per canonical record, in arrival order, with an explicit
overflow flag. Replay of a pair is not an additional observation. An app is
a capture channel; a source is supplied metadata, not verified evidence.
Legacy scalar fields are unverified and never promoted into observations.
Fixture sources are short, synthetic strings.

Frozen paired cases and gates:

1. Same statement and different sourced app, both write orders: two
   observations with intact pairs under one ID; no mixed pair.
2. First app has no source: independent unsourced/sourced observations; no
   borrowing the source for the first app.
3. Repeated same pair: one observation, one record ID.
4. Distinct relevant content: same two ranked facts in both variants; the
   duplicate does not consume the second slot.
5. Pre-existing mixed legacy metadata: only the newly supplied pair counts
   as a structured observation; report legacy uncertainty.
6. Five different pairs plus replay: keep four pairs with an overflow flag;
   report the exact omitted scope. This is a known retention limit.
7. Actual encrypted copy/restore: the two pairs survive an archive taken
   before deletion. Active deletion of the canonical memory erases both pairs
   and a subsequent archive does not bring them back. A prior copy can still
   restore them: this is a blocker for any claim of backup-wide forgetting.

8. Non-identical literal statements collapsed by the existing normalizer:
   never attach the second source as a verbatim witness of the retained text;
   explicitly flag that variant evidence was withheld.

Require no cross-pair synthesis, no loss in retrieval slots on cases 1–5, and
an explicit limitation in 6–7. Only advance the design to an independently
tested candidate (not production) if the gate passes. Before production,
test metadata confidentiality/size, pagination invalidation, previous copies,
and independent replay/retrieval, including paraphrases. No accounts,
paid models, deployment or sealed benchmark partition.
