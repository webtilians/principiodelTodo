# AMS-DEV: make repeated delivery compete once, not forget it

**Protocol fixed before the local run.** After #327, test a reversible way to
reserve visible space for evidence without rejecting admission. On one SQLite
snapshot and one hybrid ranking (hash embeddings, eight candidates, no access
writes), compare K=2 plain, text-only dedup, and replay contraction. All arms
share an upper budget of 160 UTF-8 bytes of evidence text (a reproducible size
proxy, not a model token count). The same fresh read, scope grant and active
status are required before any arm emits an ID. The research fixture passes
verified provenance out of band. Do not treat metadata supplied by an agent
as proof of identity. Never alter the original store, admission, or access.

The conservative contraction shares a context slot only when exact bytes,
verified source, event, revision and scope agree. No verified origin means no
contraction. Do not conflate distinct sources, versions or contradictory
renderings. Independently address the omitted record by exact ID. This is
a selection-at-retrieval diagnostic, not yet learned admission or a guarantee
that the current ingestion path creates these duplicates.

Gate: in the constructed replay case, show the later needed detail without
losing the replay's representative. In the independent-source, version,
contradictory-byte and unknown-source controls, preserve the two stable source
identities; text-only dedup is a counterfactual, not a deployable arm.
Preserve the budget and no-access-write rule. No forgotten, unauthorized, or
wrong-scope row is visible. If any protection regresses or the needed detail
does not fit, report it and do not recommend promotion. No claims outside
these DEV cases; compare later with rare delayed evidence on independent data.
No PII, model, sealed corpus, production integration or irreversible action.

## Local result

Ten new constructed cases pass (18 tests together with #212). In the
deliberately duplicated real SQLite ranking, plain top two returned two
copies of the same event, while verified contraction surfaced the needed
detail as a second source. The omitted copy was still retrievable by ID.
Text-only contraction incorrectly hid one evidence ID in four provenance
controls; verified contraction kept both. Changed bytes for the same event
were not collapsed. Wrong scope, unauthorized and purged controls stayed out.
A UTF-8 byte budget too small for the second source prevented backfilling.
Access counters remained unchanged. This establishes the guarded behavior,
not the frequency of replay in real traffic nor workload gains.
