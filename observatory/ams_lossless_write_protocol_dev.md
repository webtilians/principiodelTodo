# AMS DEV: compare throwing away evidence with packing it losslessly

Measure whether a plain lossless archive invalidates the apparent need for
write-time filtering at 60% and 80% of original serialized bytes. Three already
public-derived DEV banks (Strava/Apple, Python 3.12 and PostgreSQL), no replay
injection. Freeze original corpora, gold and eight arrival orders before running.
Same evidence queries and SQLite HashEmbedding128 hybrid top four; no labels
available to admission. Measure per question evidence stored/retrieved, complete
questions and losses relative to raw recent-fit; compare to raw save-all.

Compare recent-fit raw JSON lines (skip an oversized next item), the same
recent-fit with individually compressed, length-prefixed frames, and newest-first
retention of contiguous groups of up to four records with a length-prefixed
zlib frame per group. Whole compressed corpus is a nonrandom-access ceiling,
not a storage proposal. Charge framing and never truncate a record. Each
represented record must round-trip exactly, including ID, occurrence and source.
No online eviction, access-time signal, semantic summarization, modification of
data, database index or production policy. Bytes are archive bytes, not SQLite
pages, RAM, tokens, latency or cost of surgical deletion. Counts are correlated.
A safe storage-only candidate must fit all originals in every order at the same
cap, and then match raw save-all retrieval exactly. Keep failures even when
aggregate evidence improves.
