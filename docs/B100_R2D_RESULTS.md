# R2-D | Blind verification | 2026-12-16

**Reject under the [frozen protocol](B100_R2D_PROTOCOL.md).** [Paired plans](https://github.com/webtilians/principiodelTodo/actions/runs/49822207859) and [offline audit](https://github.com/webtilians/principiodelTodo/actions/runs/49822467462). All 25 pairs completed. 120 calls to gpt-5.6-luna, 266170 input and 2962 output tokens. No production writes.

Each cell gives missed linked sources / extra unlinked sources / distinct plans over five trials. One selected clause counts as touching its source. Source links are proxies, not clause annotations.

| Profile | Linked / total | Initial | Verifier | Intersection |
|---|---:|---|---|---|
| 0003 diagnostic | 8/54 | 8/4/4 | 3/10/3 | 8/1/4 |
| 0054 diagnostic | 0/116 | 0/34/4 | 0/53/3 | 0/32/4 |
| 0059 new | 3/21 | 0/0/1 | 0/1/2 | 0/0/1 |
| 0067 new | 30/84 | 18/142/5 | 65/91/5 | 72/59/5 |
| 0069 new | 0/87 | 0/5/1 | 0/5/1 | 0/5/1 |

New slots only: 18 to 72 misses out of 165 linked exposures, 147 to 64 extras out of 795 unlinked exposures. All changes come from 0067. Repeated trials are correlated. The verifier alone already misses 65 there. Intersecting clause IDs loses seven additional hits relative to that reader. Agreement did not stabilize plans on 0067, 0003 or 0054.

Both readers use the same model with distinct prompts, same 40-source batches, no access to each other's outputs. Identical clauses share IDs. The inherited MAM provenance check validates source spans, not semantic equivalence. No live graph traversal. This is a shadow diagnostic on the first request per instance, not a benchmark score.

## Exploratory replay

Missed / extra sources in one aggregate plan per profile. Votes are counted per exact span over ten readings. No new inference.

| Profile | Any vote | At least 6 | All 10 |
|---|---|---|---|
| 0003 | 0/10 | 1/0 | 4/0 |
| 0054 | 0/12 | 0/11 | 0/1 |
| 0059 | 0/1 | 0/0 | 0/0 |
| 0067 | 2/47 | 12/15 | 20/5 |
| 0069 | 0/1 | 0/1 | 0/1 |

**Measurement issue.** Zero linked prior turns cannot be treated as a negative control. In 0069 the request concerns a senior promotion and the unanimously selected unlinked clause explicitly mentions a promotion to senior software engineer. In 0054 the unlinked commute matches both endpoints of the request. This revises the negative-control interpretation of 0054 in C.2. In 0067 the user asks for removal of event information; a marathon date is plausibly relevant, but requires context. The proxy alone cannot establish over-deletion. Eight distinct linked sources were vetoed in every trial on 0067.

Next audit the mapping from target IDs to prior utterances, including revisions, before changing prompts. Label disputed clauses in context blind to model decisions and source links, allow ambiguous judgments and retain raw link metrics separately. Use fresh profiles for confirmation.
