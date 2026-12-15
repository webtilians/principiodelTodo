# AMS DEV: compare actual SQLite image sizes at matched provenance

Freeze the logical-note design at #329 2c23d87. Compare to a flat SQLite
table with one full text per source revision, same scope, logical note and
revision IDs. Keep 256 text groups and test 1, 2, 5 and 20 independently
addressable revisions per group at exact body sizes 64 and 1024 bytes.
Verify all exact reads in each arm. Measure uncompressed serialized SQLite
image bytes (includes tables, indexes, unused pages). Do not count tokens,
latency, storage of live traffic, encryption overhead, contextual ranking
or deletion markers; no deletions in the workload. No outcome based on
run timing. This is a storage trade-off against a provenance-preserving
baseline, not a comparison with the lossy legacy note reinforcement.

## Observed (SQLite 3.55.0)

`PYTHONPATH=src:. python -m observatory.ams_storage_cost_dev`

| Bytes per text | Originals/text | Flat image | Shared image | Relative to flat |
|---:|---:|---:|---:|---:|
| 64 | 1 | 57,344 | 122,880 | +114.3% |
| 64 | 2 | 102,400 | 155,648 | +52.0% |
| 64 | 5 | 241,664 | 245,760 | +1.7% |
| 64 | 20 | 925,696 | 684,032 | -26.1% |
| 1024 | 1 | 376,832 | 1,617,920 | +329.3% |
| 1024 | 2 | 737,280 | 1,650,688 | +123.9% |
| 1024 | 5 | 1,826,816 | 1,740,800 | -4.7% |
| 1024 | 20 | 7,278,592 | 2,179,072 | -70.1% |

Both designs reopened the same 14,336 original IDs across all workloads.
Unique payload rows are not proof of disk savings: the shared schema stores
an index on the exact bytes as well as a body row. A compact fingerprint
index with exact equality checked on the actual payload is the next
candidate to compare; do not infer equality or permissions from a hash.
These measured mixtures do not establish prevalence, a universal crossover
point or a deployment policy. No changes were made to the tested schemas.

## 16 Dec: compact lookup index, exact-byte equality unchanged

Kept the frozen arms and ran a third isolated layout. Index only
(scope, SHA-256), then verify the exact bytes within that bucket. Source
identity, access checks and note-level forgetting stay independent of the
fingerprint. A forced equal fingerprint for differing bytes stored two
payloads, and forgetting the first left the other readable. Both layouts
passed the sealed-restore controls. 56 focused tests passed.

The 64-byte workloads occupied the same number of pages as the earlier
shared layout. The 1024-byte compact sizes at 1/2/5/20 origins were
438,272 / 471,040 / 561,152 / 999,424 bytes, respectively. Relative to the
flat layout, the unique-text workload still cost about 16% more, while two
origins saved about 36% (matching all exact reads across all three arms).
This is a SQLite image-size result, not a latency or production claim.
The lab instances are single writer. Multiwriter identity and atomic
admission, production traffic, migrations and retention remain unverified.
