# MAM-S1.7B | Live hybrid rejected at unrelated updates

[Protocol](https://github.com/webtilians/principiodelTodo/blob/9812de5a67cc7338c480aca0016c3c5b45e63351/docs/MAM_S17B_PROTOCOL.md) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50121403548) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50121536734) · [Offline audit](https://github.com/webtilians/principiodelTodo/actions/runs/50156865349)

**REJECT.** One protected check failed and two new states failed. Retain
the prior reference. No retries, production changes, DEV or Lite use.
Code and tests locked 95a68564cbec0476c7e662138752cc87be788bd9.
Input signature 1e7fbe522baca9ac808e090058809932a2de67bc7c5674ed2a74b38f88b887cd.
Preflight passed 26 tests and reproduced all 426 S1.7A retrospective checks.
Live gpt-5.6-luna temperature zero, reasoning none, two workers per panel.

| Panel | Checked | Complete histories | Bypassed decisions | Calls | Tokens | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|
| Historical |144/144|—|0|144|34528|69.752|
| Structured additions |192/192|—|0|192|48573|90.297|
| Original sessions |59/60|11/12|10|62|19949|32.413|
| Probe |30/30|6/6|12|24|7571|15.662|
| Unseen bilingual |58/60|10/12|12|60|18512|33.958|

425/426 protected. The structured panel had 334/336 correct raw IDs and
336/336 checked. The original sessions passed 24/24 links and 35/36
pending states. Probe passed 12/12 links and 18/18 pending. All 30 session
inventories and independent spans matched. New panel: 34/36 links, 24/24
pending. English and Spanish each passed 14/15 initially explicit and
15/15 initially ambiguous. Each language had 5/6 whole histories.
There were two simulated withdrawal misses, zero collateral removals and
no rebuild drift. No test of physical deletion.

22/90 protected and 12/60 new session decisions bypassed inference.
482 API calls (336 structured, 30 extraction, 116 session decisions),
129,133 tokens. Bypasses are relative to calling on every turn, not a
measured percentage saving in tokens. Times are per parallel job.

## Paired offline audit

All five artifact hashes verified. Replaying all 486 checks without
inference reproduced the recorded outcomes. Indices below are zero-based.

- Original (4,1): unrelated mention of Elm Foundry. Luna chose keep (-1)
  without a prior link. State stayed pending, but the action was invalid
  and remains a failure under the frozen rule.
- New (0,1) and (6,1): English and Spanish variants of the same pattern.
  The initial 15:55 link was valid. A friend living near a different venue
  triggered pending (0), despite no change to the original assignment.
  Both recovered on the next clarification. The two failures stand.

Next hypothesis: classify the relation of an update to a fact separately
from the state transition. Explicitly unrelated means preserve the current
state whether pending or linked. Only a supported conflict or retraction
may suspend an established link. Treat uncertainty about update relevance
separately. Freeze and validate on all 486 regression checks plus new cases
before promotion. No post-hoc rescoring. These synthetic histories are consumed.

## Live answer SHA-256

- old c831960c22e0ffd3f5be094a33d4ff683ba112f8763df1794c05805f4d8dc21e
- fresh 19d3c28a0f2caf2698b48db63ba5392eabbb027621ff00c91dcc58c42a0238de
- raw 05d5b5a97b3269c7489b27afa659b82ac6362bdbd80ded3bb9a703d8fd1f671b
- probe 082d5a031f1a05b531a0d90731690989ea04df8fc55f14645093142d60a053f7
- new a6de20dd545c6ab43b0c4b30e6506fbd08eab70a2fda085a0bc0ca4e6e889d27
