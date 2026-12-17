# MAM-S1.8 | Reject promotion despite 96/96 new states

[Protocol](https://github.com/webtilians/principiodelTodo/blob/360e508640737b961cf9d01791c918777e8169fe/docs/MAM_S18_PROTOCOL.md) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50158199682) · [Live inference](https://github.com/webtilians/principiodelTodo/actions/runs/50158326003) · [Paired replay](https://github.com/webtilians/principiodelTodo/actions/runs/50158807569)

**REJECT.** 472/486 protected, down from 483. All three prior misses
recovered, 14 earlier successes lost. The independent panel passed 96/96.
No averaging, retries, deployment, benchmark access or changes to older readers.

Frozen code 7432ea908b8207a947ebd294e1cff8a1a982e45e, signature
52871eb5801dea78ff70624b703538ff5c2bb589ce913d72135bf55cbba297f8.
28 preflight tests passed and the S1.7B baseline reproduced all earlier
outcomes. Live gpt-5.6-luna, temperature 0, reasoning none. The offline
audit checked all six output hashes and replayed all 582 results. The
paired artifact contains the keys and transitions for all protected cases.

| Panel | Prior | Checked | Whole histories | Skipped | Calls | Tokens | Job seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical |144/144|144/144|—|0|144|34528|68.900|
| Structured additions |192/192|192/192|—|0|192|48568|87.724|
| Original sessions |59/60|56/60|10/12|10|62|24004|33.045|
| Probe |30/30|20/30|4/6|12|24|8989|14.436|
| Earlier bilingual |58/60|60/60|12/12|12|60|22372|33.390|
| Unseen interruptions |—|96/96|12/12|12|96|37677|47.263|

578 calls (336 structured, 42 extraction, 200 semantic decisions).
46 of 246 session decisions bypassed. 176,138 tokens total. No token
saving claim. Times refer to parallel jobs. Both structured panels also
had 336/336 raw IDs. New histories passed 48/48 in each language and 12/12
at every turn, including both interruptions, indirect replacement, dispute
and final clarification. Live raw and probe jobs failed their gates. The audit verified those failures.

## What changed (zero-based case, turn)

- Recovered raw (4,1) and bilingual (0,1), (6,1). Unrelated input now
  preserves both pending and established state.
- Raw cases 2 and 9 lost turns 0 and 1. In both, a Friday event in the
  actual inventory shared its weekday with an unbooked hypothetical event.
  The evidence generator masked the listed triples but left the hypothetical
  Friday eligible. Luna selected it. The next unrelated turn preserved a
  false link. Four simulated collateral removals, no withdrawal misses in
  scored trajectories. The guard checks uniqueness, not assertion scope.
- Probe cases 0 and 2 lost all five states each. The unchanged extraction
  prompt returned "requires a badge" instead of "One session requires a badge".
  Event inventory and independent preference matched. The frozen exact span
  gate invalidates both trajectories before ledger scoring. This is a live
  regression under unchanged extraction code, not proof of a transition bug.

## Next experiment

Protect all 582 outcomes as regression fixtures. Separate upstream extraction
variance from transition behavior with a paired fixed-extraction control
and a fresh live arm. Test source-clause boundaries and assertion status
before accepting an attribute as evidence. Include negation after the clue,
shared weekdays, hypothetical bookings and multiple facts in one clause.
Do not blindly expand excerpts across independent details. Freeze new cases
before execution. No inference about production or physical erasure.

## SHA-256 of archived outputs

- old c831960c22e0ffd3f5be094a33d4ff683ba112f8763df1794c05805f4d8dc21e
- fresh 2b55e21a562858416c0283b23fa03a24e65cb77ae5e95cb04d483c590973829f
- raw 5f480879a344225564b6005a0d22e917f6aa40d2875ce48ab64f7e661d4804d1
- probe 6938704b009f6f5393fae9f19c96a169c196bacf2385990d21c611a781f9d3dc
- new eb8989e5d2d6cb236585125f4ad657317a7d21872b23aba5c976d5b12f3c3b80
- interruption 77f66fb3051228d7d843cf382c009006f9173082ddea4f44d4576aca5b673e4c
