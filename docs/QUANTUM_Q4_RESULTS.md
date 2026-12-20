# Q4 | No replicated crossover in the tested range

[Protocol frozen at 36cdca0](QUANTUM_Q4_PROTOCOL.md) and [full CSV](QUANTUM_Q4.csv).
All four prespecified density crossings fail. Zero of 72 factorial cells clear
the exploratory joint gate in both partitions. Stop this circuit as a general
candidate. The strongest heuristic was marginal packing followed by local swaps.
Validate that heuristic against fresh downstream RAG before product decisions.

| Expected utility / optimum (%) | Discovery | Replication |
|---|---:|---:|
| Marginal plus local search |98.039|98.184|
| Marginal |96.406|96.152|
| Graph phase |89.641|89.434|
| Split phase |85.551|85.562|
| Uniform |85.456|85.735|

Graph phase vs marginal in the Q3-like cell went from +0.276 to -0.541 pp,
winning 13 then 11 seeds of 30. Local search scored 98.767 and 99.047%.
This is a matched design analogue, not a replay: weights, seeds, graph chords,
headers and the conflict premium differ. Only full day-2 snapshots are used.

For 17-64 feasible sets graph phase reached 96.746/96.741 vs local 97.210/96.863.
Above 256 it fell to 85.161/84.579. Scaling draws to ceil(K/4) raised the latter
to 94.891/94.629. K is an observed correlate of length and budget. These bands
are descriptive, not isolated causal effects. No K <=16 observations. Conflict
stress changes priority by design, not uncertainty inference.

Checks: all 4320 feasible counts and optima independently recomputed by Python
set enumeration using the audit in tests. Equal costs across stress levels,
MAM evidence and status checks, rendered full and selected classical packets,
dense circuit check and explicit best-of-two calculation passed. No protocol
changes. Ideal compressed simulation enumerates feasible states and uses exact
order statistics. No device, runtime advantage, user data or product changes.

From repo root in PowerShell, Python 3.11 and NumPy 2.4.6:

    $env:PYTHONPATH="src;."
    python -m observatory.quantum_q4 replay.csv
    python -m observatory.quantum_q4_report replay.csv
    python -m pytest -q tests/test_quantum_q4.py tests/test_mam_unified_contract_v3.py tests/test_adaptive_context_v3.py

Local targeted run including Q1-Q3: 41 passed, 2 optional integrations skipped
(mcp, cryptography unavailable). Earlier branches are not dependencies.

## Stratified output

Columns after group: split (0 discovery, 1 replica), seeds, marginal, local,
uniform, split phase, graph phase, then same three samplers at ceil(K/4).
Final list counts graph wins over the first four controls. Mean within seed
then across seeds. Bands 1/2/3 are 17-64, 65-256, >256. Stress 1 adds conflicts.

```text
('all',) 0 30 96.406 98.039 85.456 85.551 89.641 90.476 90.87 93.979 [0, 0, 30, 30]
('all',) 1 30 96.152 98.184 85.735 85.562 89.434 90.833 90.859 93.843 [0, 0, 30, 30]
('7', 'low') 0 30 97.835 98.765 87.133 85.669 92.046 88.443 87.105 93.439 [0, 0, 30, 30]
('7', 'low') 1 30 97.371 98.824 87.909 85.488 92.096 89.314 87.03 93.63 [2, 0, 30, 30]
('band', 2) 0 30 96.636 98.073 85.512 86.853 89.359 90.294 91.65 93.117 [0, 0, 30, 29]
('band', 2) 1 30 96.676 98.414 85.99 86.792 89.555 90.694 91.552 93.207 [1, 0, 30, 30]
('budget', '1500') 0 30 95.317 96.876 86.546 87.78 93.808 87.351 88.7 94.112 [9, 4, 30, 30]
('budget', '1500') 1 30 95.359 97.189 87.298 88.041 93.952 88.233 89.015 94.303 [11, 4, 30, 30]
('length', 'short') 0 30 97.103 98.498 84.44 85.134 85.71 92.094 93.092 92.897 [0, 0, 29, 20]
('length', 'short') 1 30 96.993 98.992 84.883 85.042 85.76 92.47 92.882 92.993 [0, 0, 25, 23]
('stress', '0') 0 30 96.029 97.754 85.37 85.464 89.819 90.452 90.835 94.053 [0, 0, 30, 30]
('stress', '0') 1 30 95.981 98.072 85.479 85.304 89.497 90.656 90.65 93.848 [1, 0, 30, 30]
('budget', '2000') 0 30 96.493 98.292 85.665 85.0 89.812 91.638 91.294 94.794 [0, 0, 30, 30]
('budget', '2000') 1 30 96.009 98.492 85.781 84.976 89.452 91.84 91.25 94.502 [1, 0, 30, 30]
('budget', '2500') 0 30 97.409 98.951 84.156 83.873 85.304 92.44 92.617 93.033 [0, 0, 27, 26]
('budget', '2500') 1 30 97.087 98.873 84.125 83.669 84.897 92.425 92.311 92.723 [0, 0, 24, 24]
('7', 'medium') 0 30 96.445 98.189 85.963 85.516 89.23 87.619 87.05 91.209 [1, 0, 29, 29]
('7', 'medium') 1 30 96.526 98.616 86.62 86.069 89.09 88.417 87.713 91.07 [2, 0, 27, 29]
('7', 'high') 0 30 97.536 99.202 89.638 92.608 90.689 91.121 93.89 92.279 [0, 0, 25, 3]
('7', 'high') 1 30 96.344 98.33 89.541 91.896 90.626 91.07 93.421 92.294 [4, 1, 21, 3]
('stress', '1') 0 30 96.784 98.325 85.541 85.638 89.463 90.5 90.906 93.906 [0, 0, 30, 30]
('stress', '1') 1 30 96.322 98.297 85.991 85.82 89.371 91.01 91.068 93.837 [0, 0, 30, 30]
('band', 1) 0 30 95.554 97.21 88.837 87.922 96.746 85.727 84.752 94.617 [19, 11, 30, 30]
('band', 1) 1 30 94.811 96.863 89.384 88.01 96.741 86.197 84.61 94.508 [18, 15, 30, 30]
('length', 'long') 0 30 95.71 97.58 86.472 85.969 93.573 88.858 88.649 95.062 [5, 1, 30, 30]
('length', 'long') 1 30 95.31 97.377 86.587 86.082 93.107 89.195 88.836 94.692 [8, 1, 30, 30]
('7', 'medium', '2000', 'long', '1') 0 30 95.148 98.767 88.198 84.335 95.424 88.369 84.482 95.572 [13, 4, 28, 27]
('7', 'medium', '2000', 'long', '1') 1 30 95.548 99.047 88.206 86.245 95.007 88.447 86.448 95.211 [11, 2, 28, 27]
('10', 'low') 0 30 97.386 98.143 82.033 80.561 90.896 91.435 91.532 97.224 [1, 1, 30, 30]
('10', 'low') 1 30 96.629 97.666 82.025 80.312 90.41 91.367 91.162 96.887 [1, 0, 30, 30]
('band', 3) 0 30 96.635 98.533 83.177 82.279 85.161 94.083 94.231 94.891 [0, 0, 30, 30]
('band', 3) 1 30 96.211 98.693 83.058 82.106 84.579 94.042 93.932 94.629 [0, 0, 29, 29]
('10', 'medium') 0 30 95.356 97.341 80.716 81.634 86.594 90.681 91.936 94.38 [1, 0, 30, 30]
('10', 'medium') 1 30 95.748 98.24 80.99 82.122 86.399 91.039 92.506 94.183 [0, 0, 30, 30]
('10', 'high') 0 30 93.879 96.598 87.253 87.319 88.391 93.557 93.711 95.346 [8, 1, 21, 18]
('10', 'high') 1 30 94.292 97.43 87.323 87.486 87.981 93.788 93.32 94.991 [7, 3, 16, 15]
Passing cells []
7 medium False
7 high False
10 medium False
10 high False
```
