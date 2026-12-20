# Quantum Lab Q2 | MAM evidence packing | 2026-12-20

Frozen before runs on master 1b6a3b9. Is association-aware sampling better than
equally sampled feasible search, an association-blind phase and grouped greedy?
Does respecting associations help classical packing? Offline synthetic DEV only.

30 new random.Random seeds 2026122100..2026122129. Per seed eight independent
scopes in order: replacement, revocation, conflict, corroboration, four single
assertions. Each scope draws integer weight 40..100 then each of its originals
draws 180..480 repetitions of " x" after a short action/target/value header.
Use the actual observatory.mam_unified_contract.resolve on each full trusted fixture
with coverage certified. Derive bundles ONLY from returned evidence_ids.
Require active, revoked, conflict, active then four active. No model or personal data.
These are explicit provenance associations, not a test of learning links.

12 binary decisions, 2000 adaptive_context PRETOKEN units including _render JSON.
Objective: sum scope weights only for complete proofs. Partial bundles earn zero
and never imply an answer. Report mean fraction of enumerated optimum (primary),
complete pair count, partial pair count, exact hits, paired seed wins and median ms.
Use additive costs checked against rendering. Audit every returned packet.
No reuse of Q1 results as control.

- Adaptive _pack by weight split equally among evidence items per unit cost.
- Grouped greedy by whole proof weight/cost, skip nonfits. Exact grouped 0/1
  knapsack DP plus independent exhaustive reference over all 4096 masks.
- Uniform feasible, blind phase (split weight additive), MAM phase (objective).
  Same feasible masks in ascending order, ideal uniform initial amplitudes,
  two layers each applying exp(-i*pi*score/150) then reflection 2*mean-state.
  NumPy ideal Grover-mixer QAOA simulation in compressed feasible basis.
  Draw 64 times per arm, best true objective, first tie. Three repeats per seed
  with default_rng([seed,rep]) shared uniform quantiles across arms. Equal-weight
  seeds after averaging repeats. Include feasible construction and phase tables
  in sampling time, exclude shared data preparation and result audit.
- Advance sampler only if >=2 percentage points over ALL three of uniform,
  blind and grouped greedy, zero overflows, exact DP agreement and dense circuit
  check. Otherwise stop this sampler. Investigate classical bundling separately
  if grouped greedy beats split by >=5 points. No tuning or production inference.
  Exponential state preparation, disjoint evidence, proxy tokens and handcrafted
  weights preclude any claim of speedup or retrieval improvement.
