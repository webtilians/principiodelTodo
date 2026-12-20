# Briefing latency V1 — results (2026-12-20)

Protocol: [BRIEFING_LATENCY_V1_PROTOCOL_2026-12-20.md](BRIEFING_LATENCY_V1_PROTOCOL_2026-12-20.md). Initial baseline actual core at c3835eb, verified equal to master 2d9e28dabbbe81adaf4cf63d528404321cd45625 for all code. The run is a controlled synthetic SQLite/AgentMemory experiment on Windows (Python 3.11.9). It does not measure the production transport, remote addenda or server deployment. The live earlier 23.556 s median was from the connector on the user's actual account; do not extrapolate the following numbers to that service.

## Equivalence and timing

76/76 small frozen output SHA-256 values match across both baseline runs and the final candidate. All four timing scenario outputs also match byte-for-byte by SHA-256, with identical character counts and scope sizes. Candidate and both baseline runs use three calls per scenario; report median ms. An intermediate candidate run overlapped the regression suite and was discarded for timing attribution. Because machine load changed during the session, a second baseline run was made immediately before the final candidate; both baseline runs are retained. The final candidate meets the gate even against the faster initial baseline.

| Scenario | Initial baseline ms | Recheck baseline ms | Final candidate ms | vs initial | vs recheck | Same output |
|---|---:|---:|---:|---:|---:|---|
| 512/global_recent | 695.253 | 1029.535 | 57.161 | 12.16x | 18.01x | yes |
| 4800/scoped_empty | 711.089 | 1164.904 | 378.673 | 1.88x | 3.08x | yes |
| 4800/scoped_recent | 865.486 | 1441.205 | 403.265 | 2.15x | 3.57x | yes |
| 4800/global_recent | 778.688 | 1335.374 | 425.622 | 1.83x | 3.14x | yes |

Actual large synthetic store: 4,799 active records, scoped Atlas 2,833. The 512-record fixture has 511 active records. Synthetic records are shorter and have different match distributions from real production data.

## Profile and implementation

- Baseline profile of scoped recent: `_plain` invoked 46,202 times, `words_of` 11,592, `same_text` 11,509. Final profile: `_plain` 2,824, `words_from_key` 2,833, canonical text keys 2,823. Approximately 94% fewer normalization calls. Profile time includes profiler instrumentation and background load, so compare operation counts rather than reporting its time as latency.
- `dict.setdefault(key, words_of(...))` computed the value even on cache hits. Replaced with explicit lookup. Same normalized tokens are used for equality and contradiction features, and ignored project-name words are cached within the call.
- Check project compatibility before normalizing two texts when they cannot compare. Preserve project matching rules, duplicate exclusion, ordering, contradiction reasons, open-item matching and all limits.
- Read one active snapshot and use it in both chronological views; preserve the saved order and the said-date order. No persistent cache, no change to stored memories or remote addenda. A new call recomputes from its own snapshot, including after forget.
- Regression fixture covers all four briefing modes, three scopes, three windows, invalid arguments and mixed data. New tests also check cache freshness after forget and one active snapshot. Existing briefing and timezone-corrected device timeline tests pass. Full-server CI remains the gate for MCP integration; local environment lacks MCP SDK. Initial broad local run had 10 device timeline failures due to absent IANA timezone data (not modified code); rerunning these with installed timezone data passed. The corrected full run completed: 1,400 passed, 85 skipped, 0 failed. The UTC suffix in the benchmark harness was then expressed as +00:00 for Python 3.10 compatibility (identical window and digests); 42 briefing/regression tests passed again.

## Raw records

- `observatory/briefing_latency_v1_baseline.json` (initial baseline and golden output hashes)
- `observatory/briefing_latency_v1_baseline_recheck.json`
- `observatory/briefing_latency_v1_candidate.json`

Next: merge only after CI, then verify deployment and repeat the three live briefing windows from PR #407; use its timing instrumentation to distinguish core/remote and client latency. No production improvement has been measured yet.

Supplementary tracemalloc run (4800 fixture, scoped recent): peak traced Python allocations 23,891,317 → 20,394,356 bytes (14.6% lower), identical hash. Excludes fixture creation; not process RSS or production memory.
