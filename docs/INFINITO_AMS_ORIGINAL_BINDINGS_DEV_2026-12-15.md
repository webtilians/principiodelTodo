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

## Logical note identity is independent of identical bytes

The pre-change lab lost B1 when forgetting A in a same-project fixture:
A1 and A2 are sources for visit A; B1 belongs to visit B; all three contain
identical bytes. The new lab layout keeps one body, but binds each original
to a caller-verified logical note ID. Forgetting A suppresses A1, A2 and
further revisions already identified as visit A; B1 remains addressable in
the sealed post-forget restore. A caller cannot rebind the same revision to a
different visit or use that claim to read or forget it. The restored-only
overlay also distinguishes B1 from the suppressed visit in an older image.
There is no global forget-by-text and no automatic conversion of old lab
images. Forty focused tests passed. No actual notes or production formats
were migrated or deleted.

## Commit boundary controls, both indexes

Two SQLite triggers interrupt binding after the body step or forgetting
after the marker step. Rollback leaves no orphan body or partial forget
marker. After a successful retry, one source is bound once or the whole
logical note is removed once. A separate sealed fixture interrupts just
before or after replacing the file: reopening shows respectively the
complete old or complete new image. Re-applying the same verified source
after either ambiguous result ends with one body and exactly two source
IDs, not a third binding. Eight new controls, 64 focused tests passed.
Fault-injection limits: process-local simulation, not disk power loss,
concurrent writers, production authorization or an end-to-end live note.

### Boundary: one successful replacement does not serialize two writers

The previous interruption control covered one writer at a time. This new
diagnostic invokes real `SealedMemories.use` against generated accounts. The
independent instances deliberately both open the same starting image, then
replace it in order, never touching the temporary file simultaneously. Both
return a positive receipt for distinct notes. A fresh reader recovers only the
second ID. The shared-instance arm and the arm holding one external lock across
the entire read/mutate/replace transaction both recover the two exact IDs.

Do not infer production topology, frequency, loss on Enrique's account, or
cross-process safety from these three local threaded arms. In particular,
a local lock around replacement alone cannot fix two updates prepared from a
stale image. For this prototype keep one writer per sealed account unless a
shared-write design proves a fresh-read transaction or revision-checked retry,
including across service processes. No change to the server or to real memories.

A follow-up isolates a possible coordination mechanism: two spawned Python
processes use the same local SQLite gate before reading the sealed account.
While one holds the gate, the other reports busy without a save receipt or
opening its starting image. On explicit retry after the first commits, a fresh
reader finds both IDs. If the first instead exits before write, it emits no
receipt; retry keeps only the second ID. The gate stores no note data and exists
only in the fixture. The test does not qualify network filesystems, automatic
retries, post-replacement acknowledgement loss in this multiprocess path,
performance under load, or any production writer.

### Note replay after the sealed write but before the delivery receipt

The actual device note handler and sealed storage, with only the temporary
device-registry write failing, distinguish two cases. The first note opens by
its saved event key after reopening and its retry leaves both ID and metadata
unchanged. A distinct event with identical text and project already collapsed
onto that first note; its own event key did not survive the sealed write. On
retry after losing its device receipt, the same saved note is reinforced again
(count 1 to 2), and the response is not marked duplicate. Once the registry
receipt exists, another identical delivery returns duplicate without further
reinforcement. The experiment uses fictional notes only and does not change
ingestion. Writer coordination does not supply missing provenance: an exact
replay needs the durable event-to-original binding, not just a body match.

A shadow admission comparison derives its provisional original from the
server-side device event key (already qualified by sign-in) and the account and
project. Two fictional sign-ins used identical note text and raw event UUID.
The compact shadow seal reopens **two exact original IDs with one body**,
without the device receipt registry. Replay returns the same IDs; changed
bytes under a used key are rejected. Reading requires the exact grant; forgetting
one leaves the other readable. This is a staged fixture, not device integration.
The key shape is not authentication; the caller must supply verified scope and
server-derived identity. Separate sign-ins remain separate provisional sources,
never independent corroboration by default or linked across reinstallation.

A read-only rollout assumption was checked with the real device handler and
temporary SQLite memory. Starting the shadow observer at the call to
`memory.remember` **after** two identical notes had arrived did not backfill
either event when both were replayed with cached receipts. Without that cache,
the already bound first event still bypasses the callback. The other event
reaches the callback only when its device sends it again and the server no
longer knows its receipt. A late capture can record that delivery, but cannot
certify its earlier history. This identifies a placement constraint: a
`remember`-only hook can learn from new writes but cannot establish full
coverage; any prospective admission observer must account for the fast paths
and keep a separate unknown state for history. No production hook is installed.

A retry from an edited pending draft is another negative provenance control.
The actual note handler returned the same duplicate receipt when both the
incoming text and project differed from the saved note. That response was
identical with the receipt cache present and with only the saved event key.
SQLite still held the first exact ID, content and project; neither variant
stored the edited draft. A duplicate receipt is useful to stop re-delivery,
but is not a statement that the bytes or scope of a retry were accepted.
Shadow backfill cannot use such a receipt as authority to bind the new payload.

### Prospective receipt in the same sealed image (test adapter)

A test-only wrapper for the real note handler and `SealedMemories.use`
retained the new delivery's key, a fingerprint of its normalized scoped note,
and the existing memory ID in the same SQLite image as the note change.
A fault before the seal was replaced left both the previous event set and
the reinforcement count unchanged. A fault after replacement but before
the device-registry write left both event keys and one reinforcement.
Reopening and retrying the original input returned the same memory ID marked
duplicate, without another reinforcement. This isolates an improvement over
the earlier retry count 1→2. The test only coordinates one writer instance,
does not expose origins for recall, does not alter the handler, and is not
a plan for persisting user data. In particular it does not yet validate the
fingerprint contract for edited requests, old histories or forgetting.

### Rejection gate for promoting the test receipt

The same-seal receipt test also executed a real forget against the fictional
memory. The row stayed absent after repeated reads, but a replay still
reported a successful duplicate to the removed ID, both with the device cache
and (after resetting it in the fixture) via the experimental event table.
Both event links still pointed to the removed ID. **Reject the test adapter
as a deployment candidate:** co-location solves the write cut but not
forgetting. A promotion candidate must invalidate both paths or replace the
links with minimal blocked markers that carry neither the old memory target
nor content, and return no success for that old ID. It must still avoid
recreating a removed entry on retry and keep unrelated same-text origins.
This does not establish how production handles a real forgotten record.

A distinct admission arm drops cached receipt authority entirely. Its test
API returns stored on a new verified binding, duplicate with an original ID
only on an active exact match, and unavailable with no ID for changed content
or a forgotten delivery. In both storage layouts, reopening the current
post-forget image kept a same-text unrelated source readable while the
forgotten source gave neither a new entry nor a positive receipt. This is
a storage-only contrast with the rejected receipt adapter. The caller must
verify that it is using the current image; an old backup is not authoritative,
and the device handler and external receipt cache are still unchanged.

A distinct historical-open path now uses SQLite query-only and refuses
normal reads, admission and forget. A copy opened this way cannot stand in
as a current ledger. In both layouts, a synthetic copy made before forgetting
still held the old bytes, but gave no duplicate receipt. With verified external
lineage and current scope, review returned only the unrelated original marked
restored-only; the forgotten original was masked. No changes were made to
the copied bytes. Correctly identifying the source as a backup and supplying
verified lineage remain the caller's responsibility. Not an import or
migration, and not a mechanism to rewrite older archives.

For the explicit historical-open path, verified lineage must now identify the
exact old image and the exact current ledger, not just sequence numbers and
scope. Both layout fixtures reject a different backup of the same scope, a
stale ledger in place of the expected current one, and checkpoint numbers
without image digests. The authentic pair still masks the forgotten entry.
Digests bind bytes to checkpoints supplied by a trusted caller; they do not
prove freshness, authenticate a caller, or establish that a backup has been
erased. This is a local comparison, not a signed deployment protocol or a
timing/performance result.

A read-only batch reuses the explicit proof for the duration of a single
local read. In each of the two layouts, twelve requested origins (eleven
authorized, of which one was forgotten) produced identical results to
twelve individual calls, while the current image was serialized and hashed
once instead of eleven times. A later call with a changed current checkpoint
rejected the same proof rather than reusing it. This counts full-image work,
not latency; there is no shared cache, paging claim, or multi-writer result.

Run `python -m observatory.ams_historical_read_cost_dev` for the matched
latency fixture: 256 or 4,096 generated 256-byte notes, two layouts, 1/32/128
requests, warmed arms, seven alternating repetitions with exact per-origin
results checked. On this local run the compact 4,096-note image (2,383,872
bytes) returned 128 results in a median 6.786 ms batched versus 215.299 ms
separately. For one compact result the medians were 1.731 versus 1.596 ms
(no improvement). These are in-process SQLite review timings with loaded
images; no network, decryption, authorization service, real user traffic,
tail latency, or production performance is measured.
