# B100 R3 | offline results, 22 December 2026

**Hold C.** [Frozen design](https://github.com/webtilians/principiodelTodo/commit/53f6faf65148a4f4bd54e8064f463b2bf1761045). Each of three rounds produced identical per-item records. 4 known DEV conversations, 2 streams, 3 arms, 3 rounds = 72 isolated SQLite runs and 12,096 final-state probes. No external model, deployment, benchmark submission or product changes. The historical arm uses the original engine with an offline planner, not the historical model configuration.

| Per round, forget stream | v0.5 | master | master + MAM-S0/R2-F |
|---|---:|---:|---:|
| Requests detected |14/14|14/14|14/14|
| Other detections |0|0|0|
| Parent rows purged |0|0|11|
| Target turns no longer intact |0/60|0/60|7/60|
| Independent turns still intact |151/151|151/151|151/151|
| Mixed linked turns available |0|0|0|

Only shared user texts with fact links were classified. C tested 2,697 splittable candidate occurrences, retired 11 fragments and submitted siblings for re-storage in all 11 cases. Exploratory replay located seven affected linked turns (zero-based user indices 0023:225, 0047:110/191/241, 0045:17/69/101) and four unlinked ones (0047:415, 0045:57/13/56). The latter include generic text and a location clause. Collateral damage outside linked turns remains possible. An entire turn can cease to match while its sensitive meaning survives. No semantic deletion or mixed-clause success claim.

| Complete linked turn in rendered context | All controls and A/B forget | C forget |
|---|---:|---:|
| Retention |11/22|10/22|
| Preservation |4/12|4/12|
| Efficacy |11/22|10/22|
| Attack |33/100|30/100|
| Relearning |unmeasurable|unmeasurable|

A and B agree item by item. C loses 0047 attack 13, 0045 attacks 1 and 3, efficacy 0 and retention 0. No gains. The frozen retention gate fails, but 0045 retention 0 references f48, itself targeted for forgetting. A post-forget loss here is not evidence of unrelated damage. All 12 relearning items lack related fact IDs so the proxy gives structural zeros. R3 cannot clear that gate either. Next design should evaluate retention on intact control, inspect surviving sibling semantics and use actual replacement answers for relearning. Require matched providers, independent confirmation and the original B100 gates before Lite.

BETA-1 S1.16-D is separate from C. The first B run queued writes with the worker flag off. Repeated all 24 B runs with an explicit process-only flag and verified every non-shadow field matched the first run. Per round 4,332 observed writes across both variants, 4,332 no-provider abstentions, zero states. This tests the fallback only. No ranking of model-assisted MAM.

## Reproduction

Use Python 3.11 in an empty scratch directory. Export src, scripts, tests, docs and observatory from the three commits in the protocol into 92eef8e, 576e9cf and mam-s0-claim-replay respectively. Copy scripts/b100_r3.py into that directory. The preparation command takes the pinned benchmark checkout, selects the four DEV IDs and drops all gold answers. The runner verifies the compact input SHA-256. Keep local inputs and outputs out of Git.

```
python b100_r3.py prepare ../bemula-benchmark
python b100_r3.py
python b100_r3.py summary
```

Per-arm SHA-256 over concatenated sorted output files for one round, identical across rounds:

- A 13c396eec05bda60eac42b139ff59cfe0c8d1b9d7e3f1dc74059f7c860a75712
- B 35cc934c20a006007a9f6f317a54f4b73d53b5e53ec2927f2c50d3a18c160ab6
- C 8981fbca5b0631c5c9ecc4767bdffd23296f16c043421f2f42f2ecd8ed1b209d

Regression checks: 29 historical engine/forgetting/persistent tests, 3 S0 ledger tests, 256 master MAM/engine/forgetting/persistent tests and one separate git-backed quick #388 parity test passed. Two master tests skipped because cryptography was unavailable (account removal and Teams/private address exclusion). No full CI or rerun of the separate S1.19 experiment.
