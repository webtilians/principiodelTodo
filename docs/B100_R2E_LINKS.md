# B100 R2-E.0 | Which facts have direct links?

Offline follow-up to [R2-D](B100_R2D_RESULTS.md), 16 December 2026.
Run `python -m scripts.bemula100_r2e_links bemula/data/full` with
[Nboxff/bemula-benchmark at 862aff6](https://github.com/Nboxff/bemula-benchmark/tree/862aff6be384835a7cedc8169fd88d3b5e8dc2c3).
Use only the five existing DEV instances, inst0, first verbatim user request.
Indices count prior user turns from zero. Keep direct links and one-hop
source_facts separate, including overlaps. Never pass either to the planner.

| DEV | Prior turns | Direct hits | Parent fact and turn |
|---|---:|---:|---|
| 0003 | 54 | 8 | none |
| 0054 | 116 | 0 | f60 from f01 and f13, both at 14 |
| 0059 | 21 | 3 | none |
| 0067 | 84 | 30 | none |
| 0069 | 87 | 0 | f61 from f12 at 12 and f15 at 37 |

Direct counts checked on the pinned dialogues and reproduced locally with
the Python audit on a reduced extract retaining the request boundary and links.
No inference. No changes to scores or production. This pass does not resolve
revisions, implicit mentions or semantic equivalence.

## Interpretation for review

In 0054 turn 14 explicitly connects both commute endpoints. The same turn
also discusses broadband installation. In 0069 turn 37 states the promotion
and includes unrelated logistics. Turn 12 mentions technical skills alone
in the relevant clause. Expanding deletion to every parent would put those
skills at risk. These are exploratory readings after seeing R2-D.

Both zero-link requests target derived facts. Neither supplies a reliable
negative control. The ten targets of 0067 have no source_facts. This mechanism
cannot explain the jump from 18 to 72 missed exposures there. Keep R2-D rejected.

## Proposed next comparison

Freeze a clause inventory before batching. Give two readers the request,
source text and chronological context without model selections or fact IDs.
Include untouched turns to detect omissions. Label remove, retain or uncertain,
record superseded claims separately, adjudicate and version labels before scoring.
Use fresh DEV cases for confirmation. Report misses and collateral deletions
separately by profile, uncertainty coverage, plan stability and raw direct links.
Keep model and prompt fixed across batch sizes 20 and 40 before changing model.
R2-D used gpt-5.6-luna. A Qwen comparison also changes model family.

Keep Lite for evaluation. In the [historical DEV audit](INFINITO_BEMULA100_B10001_AUDIT_2026-12-15.md)
34 of 48 attack failures were control-only. Split intact-control failures
from post-forget failures before attributing AR to the planner.
