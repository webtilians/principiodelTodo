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

## DEV addendum: candidate cut-off (protocol before the new run)

Distinguish the raw hybrid candidate window from two visible sources. Construct
eight verified copies followed by a rare detail at rank nine using actual SQLite
ranking. Compare all arms at the same candidate limit, first eight, then nine;
keep the same two-source and 160-byte output cap. Independently check the needed
ID at rank nine and reopen its original by ID, even when it is not shown. In
a separate fixture the ninth-ranked source is unauthorized; widening to nine
must not leak it or pretend that the tenth was fetched. Widen equally to ten
as a diagnostic, not as an unbounded strategy. The existing default is eight.
A pass establishes only the two different budget boundaries on these fixtures.

Measured on SQLite: at eight hits, plain showed two copies while verified
contraction showed one, and neither retrieved the rank-nine detail. At nine
hits shared by all arms, contraction exposed the detail beside one copy;
plain still showed two copies. The omitted original remained independently
addressable. In the unauthorized-ninth case, the detail was reached only
with an equal ten-hit shortlist, and the ninth was never displayed. Impact
of changing candidate count on real latency or task outcomes is unmeasured.
Three controls added; 21 focused tests including #212 pass locally.

## DEV addendum: device ingestion boundary

Check the real device event handler and SQLite writer from this checkout,
with temporary accounts and controlled input only. Eight identical retries
under the same sign-in, and another after clearing only the fixture's device
registry, kept one position ID. Thus the original eight-distinct-row AMS
fixture is a stress case, not evidence that these ordinary retries crowd
out recall. On the same ranking of those rows there was nothing to contract.

The same formatted position arriving through two different registrations
produced two different IDs and two different server event keys. Verified
selection kept both at the same limits; comparing text alone hid one
original. This is a provenance control, not a claim that two registrations
corroborate each other, nor a measurement of duplicate prevalence. It tests
one device writer path; imports, other ingestion paths and the cost of
larger candidate windows remain unmeasured.

## DEV addendum: identical notes can lose provenance at admission

The preceding location behavior does not carry over to declared notes.
In the real device note handler on a temporary SQLite database, two separate
sign-ins submitted the same note in the same project. Both returned success,
without a duplicate flag and with the same memory ID. Their saved device
delivery records held separate event keys, but the memory retained only the
first event key and recorded one reinforcement. All three retrieval arms
therefore saw one row: no later selector can expose two independently
addressable original notes from this snapshot. Same wording in different
projects produced two IDs in a separate control. These are isolated sends,
not personal traffic; 25 focused local tests passed. No admission changes.

Do not infer independent corroboration from reinforcement counts. Before
changing selection weights, test preserving distinct authenticated evidence
bindings separately from display text, including replay, scope, deletion and
restore semantics. A delivery receipt alone does not substitute for an
addressable source. No such migration is proposed for deployment here.
