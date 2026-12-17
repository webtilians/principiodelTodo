# MAM-S1.12 | Semantic scope results

All 870 historical keys passed with fresh inference. The two restored Spanish histories passed 16/16 states. Twelve new contrast histories passed 96/96. No change to production or benchmark code.

[Protocol](https://github.com/webtilians/principiodelTodo/commit/f24a5911f52b8249e6bc74d4f6057828a0012525) · [Pinned inputs](https://github.com/webtilians/principiodelTodo/tree/03e4ef432ff417ffcfe74c663f41432a7aa6a971) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50168432630) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50168650983) · [Offline replay](https://github.com/webtilians/principiodelTodo/actions/runs/50169299558)

The 39 automated tests passed and preflight reproduced the S1.11 archive. The offline audit matched request digests and complete reconstructed output, including the journals. Fresh responses need not be identical to S1.11 to preserve the same state.

| Panel | Passed | Calls | Tokens | Seconds |
|---|---:|---:|---:|---:|
| old | 144 | 144 | 34528 | 61.847 |
| fresh | 192 | 192 | 48573 | 86.562 |
| raw | 60 | 60 | 23214 | 28.736 |
| probe | 30 | 24 | 9005 | 14.94 |
| new | 60 | 60 | 22372 | 30.539 |
| interruption | 96 | 96 | 37675 | 43.879 |
| scope | 84 | 72 | 30090 | 33.751 |
| dialogue | 108 | 91 | 35374 | 43.569 |
| dispute | 96 | 96 | 35377 | 44.767 |
| restored | 16 | 16 | 6001 | 9.495 |
| contrast | 96 | 96 | 36282 | 50.01 |
| Total | 982 | 947 | 318491 | parallel |

## What the interventions show

The reader separates coordinated clauses while preserving source offsets, checks markers near the referenced event and allows selected adjacent resolution cues. An exclusive designation or an explicit contrast rejecting the active venue can authorize a replacement. Luna still supplies the interpretation. No extra inference stage was introduced.

- The original phrases “En el folleto el picnic es en Peña Alta y no sé cuál vale” and “La web insiste en Sala Vela pero sigue sin resolver” retained the literal candidate from the disputed turn. Both full histories passed with no target veto.
- All 12 new histories passed, Spanish 48/48 and English 48/48. Each of the eight phases scored 12/12. Both sources remained available while disputed. Negated venues were excluded in the mixed-polarity tests. There were no invalid actions, missed simulated withdrawals or collateral losses.
- Of 24 live vetoes in the new panel, 11 blocked implicit switches, 12 blocked a repeated claim after an unrelated confirmation and one blocked a new claim alongside an unrelated confirmation. The other 12 disputed states were already suspended by Luna. The forced unit-test proposals are excluded.
- Historical panels contributed five more vetoes, one in dialogue (9,3) and four in dispute (3,4), (5,4), (7,4), (10,4). The live signal can vary even when the final state is stable.

## Limits

These synthetic dialogues share templates, explicit event names and a narrow calendar schema. The two restored cases were known during development. Marker rules can still split compound names, mistake a nearby confirmation for relevant evidence or miss an implicit replacement without an exclusivity cue. This run measures state transitions rather than physical deletion, reliability in real conversations or BEMULA-Lite performance.

Next, independently author varied histories with compound names, pronouns, ellipsis, reversed clause order and multiple overlapping disputes. Preserve all 982 keys and evaluate repeated live runs separately.
