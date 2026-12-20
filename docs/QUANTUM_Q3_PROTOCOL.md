# Q3 | overlapping evidence, 2026-12-20

Frozen before runs on 2d9e28d. Does marginal packing improve over fixed proof
density when evidence is reused? Does an ideal circuit over whole scopes improve
best-of-16 selection? Offline DEV, no personal data, no training or product changes.

30 fresh random.Random seeds 2026122200..2026122229. Seven scopes each with
assertion A on day 1 and one update in order conflict B, replace B, revoke,
conflict B, replace B, revoke, conflict B. Update (received,effective) days
(2,2),(2,2),(2,3),(3,2),(2,4),(4,2),(4,4). Query as_of=known_at days 2,3,4.
Use MAM unified resolve on full verified fixtures. Validate status, value and
exact evidence against independent calendar. Mask out unavailable rows.
Per scope draw weight 20..60 then two lengths 180..370 " x" after action header.
Synthetic dependencies: undirected 7-cycle plus chords (0,2),(0,4),(2,5),
each weighted 40..100 in that order. Each edge requires BOTH endpoint proofs.
These are constructed joint questions over real resolver outputs, not learned links.

Score all complete scopes and edges, zero partial credit. Conflicts earn credit
only as explicit conflicts. Charge shared evidence once, 2000 PRETOKEN units
including Adaptive JSON. Compare on identical snapshots:
1. Split _pack (sum evenly distributed item credits per cost).
2. Static density on all 17 proofs, skipping nonfits, charging only missing items.
3. Marginal greedy over same proofs: best positive total gain per added cost
among fitting unions, repeat. Stable ties by scope then edge order.
4. Exact enumeration of 128 scope masks. Validate via independent enumeration
of visible original subsets (nonnegative costs, no benefit to incomplete scopes).
5. Uniform feasible and two ideal Grover-mixer variants over feasible scope
masks ascending. Two rounds exp(-i*pi*value/200) then 2*mean-state.
Value = full score or each edge split equally between endpoints. Shared 16
quantiles default_rng([seed,day,rep]), three reps 0..2, best true score first tie.
Validate dense mixer, budget, visibility, calendar and exact agreement.

Report mean fraction of optimum, complete edges, exact hits, median solver ms
(including sampler feasible tables, excluding common fixture and audit), paired
seed wins/ties/losses after averaging reps then days. Stratify by day.
Advance circuit only if >=2 pp above uniform, split phase and both whole-proof
greedies. Advance marginal if >=2 pp above static. Require all checks. Otherwise
retain simpler controls. No quantum speed claim: exponential feasible preparation.
Fresh equal-token RAG and downstream evidence needed before product inference.
