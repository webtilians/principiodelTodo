# Q1 | stop this formulation

[Protocol](QUANTUM_Q1_PROTOCOL.md) and [raw runs](QUANTUM_Q1.csv). 30 synthetic
ten-item problems, no model, user data or QPU. Scores are additive utility divided
by the enumerated optimum. Average the three repeats within each seed first.
Paired wins count seeds where QAOA's mean exceeds the row's. Zero paired ties.

| Method | Mean % | Exact hits | Feasible draws | Median ms | QAOA wins |
|---|---:|---:|---:|---:|---:|
| Exact enumeration |100|30/30| n/a |354.33|0|
| Density |98.217|18/30| n/a |2.18|1|
| Adaptive Context _pack by utility |96.703|19/30| n/a |1.36|0|
| Uniform |84.448|8/90|30.97%|22.63|10|
| QAOA p=1 |79.318|4/90|36.09%|350.67| n/a |

Gate failed. Maximum returned size 1999 regex pre-tokens. The phase and mixer
increased raw feasibility over uniform but reduced best-of-64 utility. A higher
feasible share can include many low-value sets. This does not exclude other circuits.
Density improves mean utility by 1.514 points over pack but hits the optimum less often.
Investigate density and dynamic programming on fresh, realistically priced packets
before considering any product change. Full retrieval quality remains untested.

Windows, Python 3.11, NumPy 2.4.6. Timings include setup per solve, exclude shared
case generation and audit. QAOA rebuilds an exponential score table each time,
already sufficient to solve the problem classically. Times measure simulator costs,
not quantum speed. No energy or hardware cost measurement.

From repo root in PowerShell with NumPy and pytest installed:

    $env:PYTHONPATH="src;."
    python observatory/quantum_q1.py
    python -m pytest -q tests/test_quantum_q1.py tests/test_adaptive_context_v3.py

25 passed, two existing integration checks skipped locally (cryptography, mcp).
