# MAM-S1.9 | Source clauses and paired extraction

[Protocol](https://github.com/webtilians/principiodelTodo/commit/107832a8f9f9518840aba3e56e025e60c84c50c7) · [Frozen source](https://github.com/webtilians/principiodelTodo/tree/2d0b15b5bc8b6fdca2c379ed64b47de7d986e481) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50161507346) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50161701052) · [Offline replay](https://github.com/webtilians/principiodelTodo/actions/runs/50162194054)

The 32 tests passed. Preflight reproduced all 582 historical outcomes including the 14 failed keys. The live evaluation retained every previous success, recovered all 14 misses and passed 84 additional states. This is a synthetic research result. No production writes or Lite benchmark runs.

| Panel | S1.8 | Live S1.9 | Fixed extraction | Calls | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| old | 144/144 | 144/144 | — | 144 | 34528 | 64.538 |
| fresh | 192/192 | 192/192 | — | 192 | 48571 | 90.306 |
| raw | 56/60 | 60/60 | 60/60 | 60 | 23214 | 30.937 |
| probe | 20/30 | 30/30 | 30/30 | 24 | 9005 | 13.656 |
| new | 60/60 | 60/60 | 60/60 | 60 | 22372 | 31.678 |
| interruption | 96/96 | 96/96 | 96/96 | 96 | 37677 | 49.473 |
| scope | — | 84/84 | — | 72 | 30090 | 37.574 |
| Total | 568/582 | 666/666 | 246/246 | 648 | 205457 | parallel |

## What changed

- In raw 2 and 9 the unbooked Friday option no longer supplies positive evidence at turn 0. Both threads stay pending through turn 1. Four states recovered.
- In probe 0 and 2, the short archived fragment uniquely identifies the complete original clause. Its boundaries now come from the source. Ten states recovered. These were the only two of 42 historical extractions with different raw text between arms. Zero differed after grounding.
- Each arm bypassed 48 historical decisions. All 198 remaining requests matched within the same case and turn, so the fixed arm shared every decision. The 246 paired outcomes agree and are not independent replications. The fresh panel bypassed 24 more decisions.
- All 12 new histories passed all seven turns, 42/42 English and 42/42 Spanish. No invalid actions, unsupported links, missed simulated withdrawals or collateral damage were observed. One fresh structured response was blocked by the existing guard, giving 192 correct final decisions from 191 correct raw answers.
- Offline replay verified the archive digests, request order and complete reconstructed outputs. The replay workflow pins all seven output hashes. Archive availability depends on GitHub Actions retention.

## Limits and next step

The new histories vary event order and entities but reuse sentence templates. A small bilingual marker list can over-mask positives or miss unseen forms of negation. A unique fragment does not guarantee a single fact in an unpunctuated clause. This run supports independent validation only. Freeze a separate set of independently worded minimal pairs, including real cancellations of an active event, competing corrections, ambiguous fragments and mixed polarity within one clause. Preserve the 666 checks by ID and veto any loss.
