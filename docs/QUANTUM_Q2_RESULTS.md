# Q2 | Group evidence first, stop this sampler

[Protocol frozen at 5422593](QUANTUM_Q2_PROTOCOL.md) before runs, [raw CSV](QUANTUM_Q2.csv).
30 fresh synthetic problems, 12 originals, eight scopes each. MAM DEV0 resolved
all 240 scopes as expected. The four pairs per seed represent replacement,
revocation, conflicting assertions and corroboration. Links are the evidence IDs
returned by the resolver given trusted claims. No live memory or model.

| Method | Mean % optimum | Exact hits | Complete pairs | Partial pairs | Median ms |
|---|---:|---:|---:|---:|---:|
| Uniform feasible |84.3603|7/90|0.933|0.700|0.32365|
| Split phase |92.4177|18/90|1.078|0.500|0.62510|
| MAM phase |90.2287|10/90|1.156|0.522|0.56770|
| Split _pack |87.8590|6/30|0.533|1.400|1.89900|
| Grouped greedy |97.2021|18/30|0.933|0|0.00530|
| Bundle DP |100|30/30|1.333|0|1.40175|
| Exhaustive |100|30/30|1.333|0|7.12860|

Paired differences in percentage points, wins/ties/losses over 30 seeds
after averaging three repeats for each sampler. All samplers use true proof
utility to choose among 64 draws. Only the phase is blind in the split circuit.

- MAM vs uniform +5.8684 (27/1/2), vs split phase -2.1890 (7/2/21),
  vs grouped greedy -6.9734 (7/0/23). Sampler fails its joint threshold.
- Grouped vs split packing +9.3431 (15/15/0). Classical follow-up threshold met.
  Partial pairs consume space but receive zero under this objective by design.
  Next test overlapping evidence and real token costs with fresh downstream queries
  against equal-budget RAG before considering product use.

All 390 outputs within 2000 pre-tokens (max 2000). DP agreed with exhaustive
search on all seeds. Additional audit enumerated all 256 whole-proof subsets per
seed with direct JSON recount and rechecked the CSV masks, utilities and sizes.
The dense matrix check passed. No protocol changes. Q1 differs in data and objective.

Times are local solver timings only. Grouped methods receive precomputed group costs,
while _pack internally recounts. MAM resolution, common preparation and audit excluded.
Compressed state simulation uses exponential feasible enumeration and ideal reflection.
No hardware, speedup, energy or product quality inference. Three batches of draws per seed
are repeated measurements, not independent problems.

Windows, Python 3.11, NumPy 2.4.6. From repository root in PowerShell:

    $env:PYTHONPATH="src;."
    python -m observatory.quantum_q2
    python -m observatory.quantum_q2 --summary
    python -m pytest -q tests/test_quantum_q2.py tests/test_mam_unified_contract_v3.py tests/test_adaptive_context_v3.py

Also ran Q1 tests locally alongside the above (35 passed combined, two existing
skips for missing cryptography and mcp). Q1 is not required on this branch.
