# MAM-S1.10 | Independent dialogue results

**Gate failed.** The unchanged S1.9 reader retained all 666 prior live checks by key. It passed 107 of 108 newly written states, 11 of 12 complete dialogues. No rerun or rescore. No production changes.

[Protocol](https://github.com/webtilians/principiodelTodo/commit/f70351b5ae6cde673b92e4ffdf0f8824573f59bc) · [Pinned inputs](https://github.com/webtilians/principiodelTodo/tree/d8a8b79b5243e4576b34cca34e402f4f27e421d1) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50164074180) · [Live Luna](https://github.com/webtilians/principiodelTodo/actions/runs/50164234433) · [Replay](https://github.com/webtilians/principiodelTodo/actions/runs/50164804742)

34 tests passed. Preflight reconstructed the 666 archived checks and 246 paired controls. The latter are excluded from the live denominator. The offline audit verified the outputs and reproduced the failure. A successful replay indicates reproducibility, not acceptance.

| Panel | Correct | Calls | Tokens | Seconds |
|---|---:|---:|---:|---:|
| old | 144/144 | 144 | 34528 | 62.75 |
| fresh | 192/192 | 192 | 48571 | 87.188 |
| raw | 60/60 | 60 | 23214 | 28.51 |
| probe | 30/30 | 24 | 9005 | 13.999 |
| new | 60/60 | 60 | 22372 | 33.175 |
| interruption | 96/96 | 96 | 37677 | 49.753 |
| scope | 84/84 | 72 | 30090 | 36.948 |
| dialogue | 107/108 | 91 | 35391 | 43.587 |
| Total | 773/774 | 739 | 240848 | parallel |

## New dialogues

Spanish 54/54, English 53/54. Initial inventory, unpunctuated ambiguity, assignment, interruption, second disputed statement, resolution, cancellation and replacement each scored 12/12. The first disputed statement scored 11/12. The reader bypassed 29 decisions. All 12 inventories and spans matched exactly.

### Dialogue 9, turn 2 (zero-based)

The broadcaster picked Pine Arena. The next message read “The league puts the cameras at Elm Court on Friday instead. I have conflicting schedules.” Luna emitted target:1. The proof correctly locates “Elm Court on Friday” at [31,50), yet the competing reports were unresolved. The code accepted the new target. The following turn restored pending status. No invalid response or missed withdrawal, but one simulated collateral loss when retracting the wrongly linked event. No real data was deleted.

## Interpretation

Literal evidence establishes which event a report names. It cannot establish that the report supersedes another. Next test an explicit distinction between a competing claim and an authoritative replacement. Keep disputed evidence pending unless a resolution is supported. Include fresh counterexamples where a clear correction must take effect immediately. Retain all 774 keys and veto any lost success.

These are synthetic dialogues written for this test with a shared event schema. Cancellation checks only assess link removal. No persistent event lifecycle, physical deletion or BEMULA-Lite score was evaluated.
