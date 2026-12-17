# MAM-S1.6 | Reject the citation-handle interface

[Protocol](https://github.com/webtilians/principiodelTodo/blob/337499477cebc4af08b6f7dd68f5673fc144cb81/docs/MAM_S16_PROTOCOL.md) · [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50118133217) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50118302960) · [Paired replay](https://github.com/webtilians/principiodelTodo/actions/runs/50118758466)

**REJECT.** Keep S1.5 as reference. No earlier code changed. No deployment.
Locked commit 2b99494fffa97fc22fdd32e451a7886bbdd550a5, signature
77f7e2caff19049c1f437051c2308592c3554371d82335c597cc6bbef1e2ac01.
All 23 preflight tests passed with the pinned artifacts. The baseline
reproduced 336/336 structured and 58/60 raw session decisions. Live checks
used gpt-5.6-luna with no retries. Both session jobs correctly failed
their acceptance gates. The separate offline audit passed and archived
s16-paired.json with case keys, prior correctness and candidate correctness.

| Panel | Prior checked | Live raw IDs | Live checked | Calls | Tokens | Job seconds |
|---|---:|---:|---:|---:|---:|---:|
| Historical |144/144|144/144|144/144|144|34528|72.414|
| S1.4 additions |192/192|190/192|192/192|192|48574|91.756|
| S1.5 sessions |58/60|58/60|56/60|72|30365|40.022|
| Independent probe |—|30/30|26/30|36|13821|21.370|

The 396 mandatory checks moved from 394 to 392 correct. Of 394 prior
successes, 391 survived. One prior miss recovered and one persisted.
The structured answer archives match S1.5 byte for byte. The independent
probe cannot offset regressions. All session inventories and detail/preference
pairs matched (12/12 and 6/6). Whole trajectories passed 8/12 (previously
10/12) and 3/6. Checked pending/resolved were 34/36 and 22/24, then 18/18
and 8/12. Simulated withdrawals missed two and four dependent details
respectively. No wrongful removal or rebuild drift. No physical deletion tested.

## Paired audit, zero-based indices

- Recovered (7,4). The cited span T4-116-121 resolves to 11:45.
- Still missed (2,2). The correct event and 16:30 were returned instead of
  the required citation handle T2-48-53.
- Regression (0,4). Cobalt Loft was literal and the event correct, but
  the resolver returned the string instead of T4-112-123.
- Regressions (5,0) and (7,0). The model assigned ambiguous details in the
  initial turn despite no eligible evidence. Both attempts were blocked,
  not counted as valid abstentions.
- Probe (1,2), (1,4), (3,2), (4,4). Correct IDs with literal text instead
  of handles. No score was retroactively repaired.

Next hypothesis: let the system bind turn and offsets when the selected
event has exactly one independently verified positive literal span.
Force explicit pending state when no evidence is eligible. Keep the
unique-event and negation checks. Freeze a new protocol before testing
and retain the 396 + 30 checks. These consumed cases are regression only.

## SHA-256 of archived outputs

- old 5ff272a9f9f8ddc5a53181bb51b9cfd6d3f0da531fce135cee3dad595951ba8a
- fresh b773ed400e2711bd9cceac2d5f54fdd9ed015681200b2aa333351788c171d694
- raw cffb7b0b55c05eb8e08b656e2a6f8e42418d98ecfcefc1c4725b39de36799409
- probe 6c5464626e5f9dfe1abcab165f5c9b7494f9c7d67cf1e78895afb3f574a198b4
