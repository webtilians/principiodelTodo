# AMS DEV: one text, separate source-revision bindings

Protocol: compare against the existing declared-note handler and sealed
restore baseline, where clustering already lost the second original ID.
Build a separate SQLite laboratory store, never a migration. Keep exact
bytes once per scope; stable source-revision IDs must resolve separately
subject to caller-verified scope and permission. A second delivery of one
original does not add a source. Separate revisions may be addressable
without implying independent corroboration. Do not infer identity or
authority from text, delivery IDs, or app metadata.

Required controls: retry across two delivery paths, distinct originals with
same text, altered bytes under a previously bound ID, wrong project and
denied source. Verify after sealing and actual backup/restore without a
registry. Test an independently created post-forget archive and replay;
keep only keyed suppression marks in the test store. Do not promise
older backups are clean, secure erasure, or signed provenance.

Observed: one content row serves two authorized exact reads. The sealed
post-write copy restores both original IDs even though the archive excludes
the delivery registry. A separate copy taken after forgetting returns no body
or original bindings, and known source IDs cannot restore the text by replay
with the same lab key. Other projects stay intact. Thirty focused tests
passed. The store is serialized through the real sealing and backup code
but not used by AgentMemory or the note endpoint. Authentication, durable
key administration, original evidence verification, concurrent writes,
upgrade/rollback, bounded retention and older pre-forget archives still
require separate tests. New unknown originals are not suppressed; these
markers cover only exact previously bound source revisions.

## Older copies are not current memory

A pre-forget image still contains and can return both old originals. In
isolated read-only review, an externally verified newer deletion ledger
suppresses those original IDs without changing either image. Lack of
trusted same-scope lineage, a newer generation, a matching ledger key or
permission yields no content. Another project not affected by the original
deletion is readable only as a restored copy, never as current evidence.
Six additional controls pass (36 focused tests total).

Generation and lineage are supplied by the test and are not derived from
SQLite, timestamps or the backup. The lab function is not a production
restore guard, does not remove existing archive bytes, and offers no proof
for missing/unavailable ledgers or for later corrections other than
explicit known forget marks. Do not automatically activate restored images.
