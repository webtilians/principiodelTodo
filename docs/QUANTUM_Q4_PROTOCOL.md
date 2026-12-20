# Q4 | Does a reproducible crossover exist? 2026-12-20

Frozen before execution on 2d9e28d. Synthetic DEV only. Q3 day 4 motivates
the hypothesis, never used as confirmation. Split fresh integer seeds
2026122300..2026122329 discovery and 2026122330..2026122359 replication.
Run and report both without tuning. Unit of replication = seed.

Full paired factorial per seed: n=7,10 scopes; cycle plus 0, floor(n/2),
or ALL missing chords (low, medium, high); budgets 1500/2000/2500 PRETOKEN
units incl Adaptive JSON; short vs long proofs; zero vs floor(n/2) conflicts.
72 cells per seed. Per (seed,n), Python Random(seed*100+n) draws for each
scope base weight 20..60 and two lengths 180..370 inclusive. Long uses both
lengths as drawn, short uses floor(0.65*length) each. Shuffle noncycle pairs
from lexicographic order then draw 40..100 for each edge in cycle then shuffled
order. First floor(n/2) scopes change from replacement to conflict in stress arm.
Use actual MAM unified resolve on full verified originals, day 1 A then day 2
B at day 2. Equal token length headers for both actions. A conflict earns
20 extra points for surfacing the discrepancy, a synthetic priority assumption:
without it labels alone cannot change Q3 scores. Two originals per scope,
pay once per scope. Complete edge bonus only with both endpoints. No partial
credit. Check resolver evidence and values, additive costs vs rendered packets,
independent optimum checks and dense reflection test.

Enumerate feasible whole-scope masks for exact optimum. Compare Q3 marginal
(best positive gain / additional cost over nodes then edges, stable ties)
and stronger greedy + best strictly improving single add/drop/swap until
stable (ties lowest resulting mask). Uniform, split phase (half each edge
per endpoint), graph phase (full utility): same feasible basis, uniform start,
two rounds exp(-i*pi*value/200) then 2*mean-state. Primary metric expected
best of 16 iid draws divided by optimum. Compute exactly by differences of
sorted score CDF raised to 16, no shot noise. Also report feasible count,
and sensitivity using max(1,ceil(feasible count / 4)) draws, same for samplers.
Full enumeration gives a classical ceiling and makes speedup claims invalid.

Primary crossover scan by density within n, averaging remaining factors equally
within seed. Threshold at medium or high requires graph-minus-marginal <=0
at previous level and >=2 percentage points vs marginal, local search, uniform
and split at threshold AND all higher levels, in BOTH partitions, with positive
paired differences in >=20/30 seeds against each control at each winning level.
Require all checks. If passed, pursue larger independent hardware-cost study.
Otherwise stop this circuit as general candidate. Report secondary stratification
by budget, size, conflict, feasible count (<=16,17..64,65..256,>256) and
Q3-like n7 medium long 2000 stressed cell. Flag any individual cells clearing
the same winning criteria in both partitions as exploratory only. No product
or retrieval inference without downstream fresh equal-token RAG.
