# Q3 | Advance marginal packing, stop this circuit

[Protocol a328a9f](QUANTUM_Q3_PROTOCOL.md) and [1170 rows](QUANTUM_Q3.csv).
30 synthetic graphs, three correlated snapshots each. Mean percentage of exact
utility by snapshot and overall. Hits count returned optima / attempts. Edges
are mean complete joint proofs per packet. Times are local solver medians.

| Arm | Overall | Day 2 | Day 3 | Day 4 | Hits | Edges | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact |100|100|100|100|90/90|5.211|0.29065|
| Split _pack |81.028|95.549|84.864|62.672|30/90|4.389|1.0044|
| Static |90.625|94.320|94.772|82.782|35/90|4.578|0.0348|
| Marginal |97.074|98.414|98.522|94.287|59/90|4.989|0.0833|
| Uniform |82.298|76.778|81.945|88.171|47/270|3.878|0.2636|
| Split phase |82.457|77.827|83.612|85.932|44/270|3.937|0.34095|
| Graph phase |84.961|78.266|80.041|96.574|89/270|4.041|0.3550|

Paired differences in percentage points and wins/ties/losses over seeds.
Equal averaging of three repeats within each snapshot then three dates.

- Marginal vs static +6.4495 (23/3/4), clears +2. Repricing all newly completed
  edges per additional cost merits fresh downstream evaluation.
- Graph vs uniform +2.6627 (23/0/7), vs split phase +2.5037 (21/0/9),
  vs static -5.6641 (8/0/22), vs marginal -12.1136 (0/0/30). Joint gate fails.
- Exploratory paired graph vs marginal by day: 0/0/30, 0/0/30, 17/3/10.
  Day 4 warrants a separate hypothesis only. More required originals also
  change feasible space size and the share explored by 16 draws. Vary budget
  and proof sizes independently before attributing this to temporal complexity.

No protocol changes. 630 resolver status/value/evidence comparisons per pass.
All 90 exhaustive checks agreed with original-subset enumeration. Every packet
fit (max 2000 regex units) and used eligible evidence only. Split can include
partial proofs, which receive zero. Coverage is certified only for the full
synthetic inputs. Synthetic edges join MAM proofs externally. This does not
evaluate learned associations, real tokens, generated answers or user data.

Compressed ideal simulation enumerates feasible scope masks. All three samplers
choose the best true score of 16 draws. Timings exclude MAM and audit. Split
recounts JSON internally. No hardware speed or production claim.

Windows Python 3.11 NumPy 2.4.6. Run from repository root in PowerShell:

    $env:PYTHONPATH="src;."
    python -m observatory.quantum_q3 q3-replay.csv
    python -m pytest -q tests/test_quantum_q3.py tests/test_mam_unified_contract_v3.py tests/test_adaptive_context_v3.py

Local run also included Q1/Q2 tests, 38 passed combined, two existing integration
skips (mcp and cryptography absent). Earlier quantum branches are not required.
