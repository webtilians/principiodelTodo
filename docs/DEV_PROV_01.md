# DEV-PROV-01: attribution evidence lost before the reader

## Question

Can the real SQLite store and MCP memory reader preserve which app saved each
source when an identical work statement is saved more than once? The signed-in
app identifies the writer of a memory, not who implemented the thing described.
No claim of software authorship is established by this experiment.

## Protocol and frozen expectations

Use a fresh file-backed SQLite store per scenario. Use AgentMemory.remember
(the implementation called by the remote MCP tool) and recall with top two,
the same project and synthetic app labels as would be injected by the server.
Close and reopen the database before recall; do not make real OAuth calls.
Compare both returned IDs, active SQLite rows, and author/source pairings in
the reader's output. Inspect at most the two exposed records. Use distinct
fictional source labels, not real commits. No models or production data.

Case | Evidence required
--- | ---
draft, then implementation source (identical sentence) | both observed app/source pairs; no hybrid
implementation source, then draft (identical sentence) | both observed app/source pairs; no hybrid
unsourced first, then sourced (identical sentence) | keep first writer separate from second writer/source; no hybrid
the same two sourced observations, with distinct text | both observed app/source pairs; no hybrid
exact replay with same app and source | one deduplicated record; no hybrid

## Gate

Content deduplication is allowed; success requires preserving genuine pairings
without surfacing a fabricated pairing or treating an app label as authorship.
Even perfect downstream logic cannot recover discarded values from the same
two records. If integrity fails on identical statements but the distinct-text
control is sound, test preserving source-bound observations at write time
before investing in another reader. Any candidate must also cover forgetting,
encrypted copy/restore, repeated saves, and legacy rows. This run adds no
product code and does not interpret real commit or model authorship.
