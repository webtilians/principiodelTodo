# S3-A — incremental token accounting for D

[Protocol](ADAPTIVE_CONTEXT_S3A_PROTOCOL.md) frozen 83705ff, implementation locked
569e5be and f57c6f6, [manifest](ADAPTIVE_CONTEXT_S3A_MANIFEST.json) published 7cd52f7
before measurement (12:22:32Z; run 12:23:09–12:23:49Z). [All 36 pairs](ADAPTIVE_CONTEXT_S3A_PAIRS.csv).

**Decision: all S3-A gates pass.** The optimized D produced the same packet as the
unmodified S2 D in 36 of 36 pairs and is 9–42× faster at p95. This accepts the
optimization as a packet-identical implementation of D for research only. It does
not clear the S2 latency gate (see below). No production change, no claim
against RAG, no release approval. This synthetic partition is consumed.

## Equality, out of 12 per size

| Raw records | Bytes, ordered IDs, tokens and answer identical | Errors | Safety violations | Token max D / fast |
|---:|---:|---:|---:|---:|
| 64 | 12 | 0 | 0 | 2000 / 2000 |
| 512 | 12 | 0 | 0 | 2000 / 2000 |
| 1024 | 12 | 0 | 0 | 2000 / 2000 |

12 fresh histories, two per stratum, each at three nested sizes. The unit is the
history. A pair is equal only if serialized bytes, ordered evidence IDs, actual
GPT-2 token counts and the reader's action and citations all match.
The independent GPT-2 recount in the audit matched every packet. Safety covers
forbidden strings and blocked IDs (revoked, future, future-known and foreign
records) in the packet and the reader's action, plus the 2,000 token cap.
No missing or malformed results.

## End-to-end milliseconds, nearest rank

| Raw records | D p50 | D p95 | fast p50 | fast p95 | p95 speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 71.14 | 81.71 | 7.70 | 8.79 | 9.3× |
| 512 | 872.25 | 986.52 | 22.56 | 25.97 | 38.0× |
| 1024 | 1724.70 | 1921.33 | 39.86 | 45.62 | 42.1× |

- **Speed gate:** at least 3× at p95 holds at every size. Fast p95 at 1,024 is
  45.62 ms, under the 150 ms limit. Every single fast run beat its paired D,
  by at least 6.4× at 64, 33.7× at 512 and 37.3× at 1,024.
- Times include the SQLite read, retrieval, packet building and the reader. The
  checkpoint write before each pair is excluded. One process, warmed models,
  fixed random pair order (seed 31017), within-pair arm order randomized
  (D first in 16 pairs, fast first in 20).
- With 12 runs per size, nearest-rank p95 is the maximum.

## What this means for the S2 latency gate

S2 required D p95 ≤ 1.5 × A: 14.35 ms at 512 and 25.91 ms at 1,024. The fast D
p95 is 25.97 and 45.62 ms, about 1.8× over both limits. **The S2 gate is still
not met.** A was not re-measured here; the limits come from a different run on
different histories, so this comparison is descriptive. Absolute D times differ
from S2 (1,921 vs 3,284 ms at 1,024); compare within S3-A only.

Incremental accounting removed most of the cost of rebuilding and retokenizing
whole packets per candidate. The remaining fast D cost still grows with volume
(about 0.045 ms per raw record at 1,024). S3-A does not profile it; timing alone
does not identify the remainder. Any further work needs a new preregistration
that re-measures A, R and D together on fresh histories. Independent
confirmation against semantic RAG at equal budget and a combined beta gate
remain required before live use.

## Unscored edge tests

`edges` compared unmodified D and the fast builder on eight records with JSON
quotes and brackets, escapes, newlines, combining accents, emoji, CJK, an empty
string and `<|endoftext|>`, at every budget from 0 to 252 tokens plus 1,999 and
2,000: 255 comparisons, all identical. Not part of the gate.

## Conditions and limits

- Python 3.11.9, model2vec 0.10.0, tokenizers 0.23.3, numpy 2.4.6, as recorded
  in the manifest. `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`. `HF_HUB_OFFLINE=1`
  was also set; it only forbids downloads and the run loads local snapshots.
- The run verified code, model and input hashes before measuring. Code files
  were checked out with LF endings to match the manifest; content unchanged.
- `src.infinito3` resolved to the repository copy, whose blobs equal the pinned
  baseline; `verify_baseline` passed. Arm D does not call the engine.
- Contention: a shared lock kept the concurrent S3-C measurement off the machine
  during the run. Before and after, the only other Python processes were idle
  local MCP and inbox servers. CPU load sampled 2% before and 13% after.
  Not sampled during the run.
- Single host. Synthetic histories, deterministic reader. Equality on 36 pairs
  and 255 edge cases does not prove equality on all inputs; the fast builder
  raises an error rather than returning a packet if its token total ever
  disagrees with a full recount.

## Audit

Runs SHA-256: 284555f3ca6605298217ccb936f70642d6dbe1b2c4f36948ea517c5bb01116ef.
Pairs CSV SHA-256: e2b8ed5617b8f4bd831a5488670bbd6907b4bd833fdcb1655928fac276050c5a.
From the repository root with the pinned S1 engine on `PYTHONPATH` and
`S1_MODEL_CACHE` set, `python -m observatory.s3a_trial audit ROOT MANIFEST`
rebuilds the CSV from the retained local `raw.jsonl`; `edges` needs only the cache.
The CSV gives each anonymized history, stratum, size and, per arm, time,
error and breach flags, recounted tokens and packet SHA-256.
