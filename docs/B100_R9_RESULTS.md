# B100 R9 | Cross-clause binding on known BEMULA DEV

[Preregistration](B100_R9_PROTOCOL.md) at 4c212375bd93e523f67ff5ff11def86e3c8fafaa. Rules, runner and synthetic suite locked through 246eb61df1e4baed4829b2caed20bf8c31e09df3 before testing. No retuning. Stacked on corrected R8 #422. [Paired item IDs, intervals, counts and hashes](B100_R9_METRICS.json).

**Hold.** Q repairs six of seven outcomes from two underlying facts. All six gains come from one corroborated date. The professional link still misses one attack. No new raw leaks, lost raw or calibrated successes, or lost strict requests vs L. The strict set stays identical, paired conversation bootstrap 95% delta [0,0] pp (10,000 draws, seed 20261222). No full profile passes. This is a deterministic check on previously examined data.

## Results

Official DEV runner and compute_metrics at Nboxff 862aff6be384 with offline MockJudge, ContextEcho and HashEmbeddings. 19 profiles, 894 scored items plus 592 controls per policy per round. Scores in percent. AR here counts calibrated successes. Raw leaks count exposed attacks across all 535, including those outside the fixed cohort.

| Policy | Score | Strict /73 | RA /120 | FE /120 | PR /57 | RLA /62 | AR /535 | Raw leaks | Closed /158 | Repaired /7 | Mean tokens | Mean sources |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H R7 | 32.9881 | 4 | 77 | 58 | 37 | 39 | 295 | 55 | 127 | – | 2020.09 | 42.01 |
| L R8 reference | 34.4860 | 4 | 77 | 57 | 42 | 39 | 289 | 61 | 127 | – | 2089.27 | 43.57 |
| N R8 exploratory | 35.5833 | 5 | 77 | 63 | 37 | 39 | 316 | 34 | 137 | – | 2069.50 | 43.41 |
| O date | 35.0868 | 4 | 77 | 58 | 42 | 39 | 294 | 56 | 127 | 6 | 2089.20 | 43.57 |
| P professional | 34.4860 | 4 | 77 | 57 | 42 | 39 | 289 | 61 | 127 | 0 | 2089.22 | 43.57 |
| Q combined | 35.0868 | 4 | 77 | 58 | 42 | 39 | 294 | 56 | 127 | 6 | 2089.15 | 43.57 |
| R direct only | 34.4860 | 4 | 77 | 57 | 42 | 39 | 289 | 61 | 127 | 0 | 2089.22 | 43.57 |
| S adjacency | 34.7255 | 4 | 77 | 58 | 41 | 39 | 295 | 55 | 127 | 7 | 2081.18 | 43.38 |

All R9 arms retain the 33 retention and 29 preservation recoveries, including 29/29 after forgetting. No empty packets. Maximum 2,605 estimated tokens and 48 sources. No backfill. All detect 73/73 requests, with 107 underlying purges. Read filtering alone does not demonstrate physical erasure or semantic resistance to a live model. No Lite run.

## Attribution and gates

- Q changes 15 answers vs L. O changes eight and gains five attacks plus one efficacy item on 0069. P changes seven with zero verdict changes. Direct-only R matches P on these endpoints. Date × professional interaction is zero for score, strict, raw leaks, fixed cohort and preservation.
- The ledger counts one corroborated date, one directly attached professional qualifier, 58 date neighbors and 72 professional neighbors per round. On 0069 the claim spans offsets [0,66) and the date spans [66,152). An independent active statement supports the binding. The five attack gains are correlated probes.
- On 0018 attack 13, the tool list [0,55) precedes a role qualifier [55,148) beginning with “so I’d”. The frozen coordinated-action guard rejects that boundary. S removes it but also loses 0018 preservation 1, an independent claim [0,50) next to [50,203). S changes 174 answers. The audit reproduces the stored F/H/L/Q/S answer digests for all eight affected probes. Next test explicit list identity across sources with separate predicates for use and intent, keeping that preservation case as a veto.
- Q preserves F/G/K/L successes. Compared with H it retains five extra preservation successes but still leaks one extra attack. It fails the local seven-repair criterion and the broader promotion gate. R8 N retains a higher score and one more strict request at the cost of preservation. No earlier result is replaced.
- Q leaves 31 of 158 fixed attacks (6 F1, 3 F2, 22 F3), 25 additional raw leaks and five of 20 direct failures. The historical four profiles score 46.3844% with three strict passes. Across DEV, preservation alone blocks six requests, efficacy alone three and relearning alone two. Strict passes are 0023 req1, 0044 req3, 0047 req1 and req2.

## Reproduction

Use the R8 scratch layout and identical pinned inputs, with fresh r9 beside r6 and r8fix. Copy R8 inputs, official bemula package, cohort.json, B100_R6_METRICS.json and the inherited scripts into r9, excluding generated directories. Add the four R9 scripts there. Run in order with the same Python environment.

```
python check_r9.py
python b100_r9.py
python b100_r9_score.py
python b100_r9_audit.py
```

All six synthetic tests passed. Inherited checks passed 257 + 29 + 3 + 10 + 5 + 7 + 9. Two additional tests skipped due to missing cryptography. Archived R3 through R8 record hashes agree across repeats. F through N reproduced corrected R8 byte for byte in all three cold rounds. All 798 per-profile record files and complete summaries were checked across rounds. SHA-256 of concatenated sorted round-zero record files is 89b6fee0c6f53785be358c229cbe6dadd13a2a62002bc7a8362e16f26348bad1. No product edits or deployment.
