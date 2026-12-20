# Quantum Lab Q1 | packing feasibility, 2026-12-20

Base 1b6a3b9. Can a shallow quantum sampler improve synthetic context packing beyond
equally sampled random search and simple classical heuristics? Offline development only.

- 30 new Python Random seeds 2026122000..2026122029, ten entries each, in order.
  Each entry draws 220..720 repetitions of " x" then integer utility 1..100, independently.
  Budget 2000 GPT-2 regex pre-tokens including Adaptive Context JSON, a proxy for model tokens.
  Maximize additive utility. No user data, embeddings, sealed partitions or downstream claims.
- Compare actual _pack by decreasing utility and by utility per standalone size.
  Enumerate all subsets for exact reference and simulator phase table, infeasible score -1,
  feasible score utility / 100. Start uniform, apply exp(-i gamma score) then
  exp(-i beta X) per wire, p=1, gamma=1, beta=pi/8. No tuning.
  Ideal NumPy statevector. Phase oracle construction is exponential.
- Best feasible of 64 draws vs uniform with identical shot count. Three independent
  repetitions per case, empty fallback. Report mean fraction of optimum, raw feasibility,
  optimum hits, paired wins and median wall time including setup. Repetitions are nested.
- Advance only if mean fraction exceeds each heuristic and uniform by >= 2 percentage
  points, all returned packets fit and simulation passes independent checks. Otherwise
  stop this formulation and diagnose classical alternatives. No deployment decision.
  Product evidence would require fresh RAG comparisons at equal real token budget.
