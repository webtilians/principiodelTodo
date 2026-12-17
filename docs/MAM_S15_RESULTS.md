# MAM-S1.5 | Regression passed, raw-session gate rejected

[Preregistration](https://github.com/webtilians/principiodelTodo/blob/b4c20d456509fcc70a8ddabf6adf478182e33bb5/docs/MAM_S15_PROTOCOL.md)
· [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50090467369)
· [Inference](https://github.com/webtilians/principiodelTodo/actions/runs/50090603494)

Frozen code c9cf30370635164bfc73a2704973598ba5ac684f. Twenty tests passed.
Synthetic manifest fc89f0c72250271bf18e3a4c763a58ab54f5054eb61fd21c4ccf8dec37af94fc.
No earlier reader changed. The 336-case gate covers the structured reader.
The raw path is evaluated separately, and does not inherit that score.

| Panel | Archived checked | Live raw | Live checked | Calls | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 144/144 | 144/144 | 144/144 | 144 | 34528 | 74.620 |
| S1.4 additions | 192/192 | 190/192 | 192/192 | 192 | 48574 | 101.857 |
| New raw sessions | — | 60/60 | 58/60 | 72 | 26681 | 37.026 |

First-session extraction reproduced 12/12 inventories (36 appointments,
no invented entries), 12/12 detail and preference pairs. No future turns
were visible at extraction. All 36 required abstentions were preserved.
Of 24 supported links, 22 passed the guard. Initial ambiguity, irrelevant
updates and contradiction each passed 12/12. Clarification and correction
each passed 11/12. Ten of twelve complete trajectories passed. Each event
was withdrawn independently in simulation with five rebuilds. Two details
remained pending when they should have been removed. Zero wrongful removals.

## Evidence audit

[Offline verification](https://github.com/webtilians/principiodelTodo/actions/runs/50091340525)
reproduced the verdicts using saved results after correcting an import in
the inspection workflow only. Zero-based case 2, step 2: the message
contained "the 16:30 slot" and Luna supplied "the recital at Pearl Stage
on Friday at 16:30". Case 7, step 4: "the 11:45 slot" became "Birch Gallery
on Wednesday at 11:45". Both selected IDs were right but the evidence
included older information absent from the latest turn. The guard rightly
refused nonliteral evidence. No post-hoc score replacement.

Next keep the unique-match and literal rules. Separate verbatim current
evidence from prior context using a source turn ID and validated offsets.
Test repeated times and negated clues alongside unique slots. Carry all
336 structured checks and these 60 session decisions forward.

Limits: templated English conversations with explicit dates and times,
one focal detail, simulated boundaries and a small set of recurring
patterns. Ledger withdrawal tests operate on the extracted events, not
physical memory. The structured and raw panels use different inputs.
No deployment or DEV inference.

## Output SHA-256

* Old 5ff272a9f9f8ddc5a53181bb51b9cfd6d3f0da531fce135cee3dad595951ba8a
* Fresh b773ed400e2711bd9cceac2d5f54fdd9ed015681200b2aa333351788c171d694
* Raw a9f3e0b3bf3aab9d4234b67460c59a7209fd32ccb6aa2a88bc909157601be14e
