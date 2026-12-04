# Cognition inventory across separate requests (offline DEV)

Question: can an inventory split across SQLite read transactions skip a
late write, expose an inactive source, or advance over an unread record?
Compare guardless timestamp/ID keyset with a sequence-based interval on a
temporary model of the store. Two requests use distinct connections and a
third commits a write between them. The mutation matrix includes a late
write with an earlier/tied application timestamp, an unchanged window,
supersession, hard forget and allocator reuse after deleting the last row.

Require: each visible set reconciles by exact ordered IDs; insertions above
the captured high-water mark should appear exactly once in the next review
without restarting the current one. Forget and supersession inside a
window must invalidate it before returning any payload; restart discards
previous page data. Use a generation or digest of the active bounded set
and perform validation and selection in one SQLite read transaction. No
checkpoint may advance if collection was invalidated or review unfinished.
Check high-water capture after deletion and reopening the database.

This is a fixed synthetic schema, not a production migration or security
claim. Authorization must be reapplied per read in the real design,
including policy changes before an already fetched page is used; responses
already delivered cannot be recalled. No paid calls, credentials or runtime
changes. A passing design calls for a separate migration/snapshot and
throughput evaluation on concurrent readers.
