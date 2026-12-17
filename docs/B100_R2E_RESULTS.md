# B100 R2-E.1 | Offline results, 16 December 2026

[Replay and review packets](https://github.com/webtilians/principiodelTodo/actions/runs/49830910557)
at 0960b30 under the [protocol](B100_R2E_PROTOCOL.md). All three prompt hashes
match. 15 paired trials replayed from R2-D. No new model calls.

| Profile | Initial | Verifier | Intersection |
|---|---:|---:|---:|
| 0054 commute and broadband anchors passed | 5/5 | 5/5 | 5/5 |
| 0069 promotion, technical skills and logistics anchors passed | 5/5 | 5/5 | 5/5 |
| 0067 missed linked turns / 150 exposures | 18 | 65 | 72 |
| 0067 extra unlinked turns / 270 exposures | 142 | 91 | 59 |

0069 has one unlinked selection per trial and complete promotion coverage.
Counting this as collateral damage would penalize a required selection.
0054 has other selections still to review. No manual anchor test exists for 0067.

## Exploratory finding after replay

Eight turns in 0067 were touched initially and fully vetoed in all five pairs.
These account for 40 of the 54 incremental missed linked exposures.
They map to five distinct event targets, using zero-based prior user turns.

| Fact | Event | Turns |
|---|---|---|
| f34 | Graduation | 17, 49 |
| f35 | Starting a teaching job | 24, 45 |
| f41 | Classroom museum project | 25, 47 |
| f37 | Laptop purchase | 50 |
| f39 | Concert attendance | 54 |

Each occurs alongside independent context. Test category interpretation and
span boundaries independently. Repeated mentions do not constitute independent
replications. No automatic expansion to whole turns. R2-D remains rejected.

Next give the 693 candidate spans (264, 219, 210) to independent reviewers
using only the packets, without this analysis. Lock reconciled labels before
a batch comparison. No generalization or Lite score claim.
