# MAM-S1.17 | Scoped uncertainty

**Gate failed. Keep S1.16-D as experimental reference.** No production changes. [Protocol](https://github.com/webtilians/principiodelTodo/commit/217baff6fe7e974243e0a1abc96500ec7250fbfe) · [overlay](https://github.com/webtilians/principiodelTodo/tree/22c23f9dc99cdb3c0270bc937542c48e14be90cf/lab/mam_s117) on #388 at e2e4b4b3487fcc21fb003f24f54ad81c89958972.

Eight tests and the prior replay passed. Three fresh paired Luna runs with identical request coupling within each panel and repetition. Each arm contributes 3,846 checks. D here is the concurrent control. The previous 3,647 score belongs to the archive. No new holdout or comparison to RAG.

|Measure|D|Scoped|
|---|---|---|
|Correct out of 1,282|1215 / 1213 / 1215|1222 / 1221 / 1222|
|Mixed out of 168|149 / 149 / 149|156 / 157 / 156|
|Complete mixed conversations out of 12|6 / 6 / 6|8 / 9 / 8|
|Audited direct decisions|78/78|87/93|
|Variable keys|19|24|
|Equivalent calls|3266|3261|
|Equivalent tokens|1,109,863|1,108,115|
|Simulated safety counts in inherited order|9, 155, 0|9, 114, 0|

Paired gains 7 / 8 / 7, losses 0 / 0 / 0. No scores changed outside multi. The mixed whole counts above use the multi panel only. The RESULT whole field in the audit sums complete histories across all panels. Only multi differed in complete histories. Additional unsupported states 9 / 5 / 5. All five additional variable keys were in multi. Repeated states do not represent independent examples.

A dispute about meals now preserves the insurance proof. Explicit confirmations of styling and delivery can succeed while travel and wrapping remain disputed. The meal verb vocabulary and grammar are narrow. Each property still starts with its own note. This does not demonstrate arbitrary topic discovery.

The six rejected direct assignments and their downstream unsupported states all concern Tienda Mar Este and Red Dock North. The scoped writer uses longest whole names via guard.literal. The inherited replay lookup uses reader.references. It cannot reproduce those proofs. A separate diagnostic checked the selected venue, day and time against the label in all 19 unsupported states. All matched, but target equality alone cannot certify provenance. No rescoring. Next test a shared span representation with independent source verification, negative controls for partial names and unseen mixed dialogues.

## Panel scores and variability

```text
panel raw D [60, 60, 60] 0
panel raw S [60, 60, 60] 0
panel dispute D [94, 96, 96] 2
panel dispute S [94, 96, 96] 2
panel fresh D [192, 192, 192] 0
panel fresh S [192, 192, 192] 0
panel scope D [84, 84, 84] 0
panel scope S [84, 84, 84] 0
panel dialogue D [99, 99, 99] 0
panel dialogue S [99, 99, 99] 0
panel probe D [30, 30, 30] 0
panel probe S [30, 30, 30] 0
panel dual D [57, 57, 57] 0
panel dual S [57, 57, 57] 0
panel restored D [16, 16, 14] 2
panel restored S [16, 16, 14] 2
panel interruption D [96, 96, 96] 0
panel interruption S [96, 96, 96] 0
panel old D [144, 144, 144] 0
panel old S [144, 144, 144] 0
panel contrast D [96, 96, 96] 0
panel contrast S [96, 96, 96] 0
panel new D [60, 60, 60] 0
panel new S [60, 60, 60] 0
panel single D [38, 34, 38] 15
panel single S [38, 34, 38] 15
panel multi D [149, 149, 149] 0
panel multi S [156, 157, 156] 5
```

## Reproduction

Use the pinned S1.16 tree as working directory. Copy the three Python files from the pinned overlay into scripts. The workflows specify the exact input artifacts. The live runner takes a panel name. The audit command python -m scripts.mam_s117 audit replays all 14 trial17 artifacts without credentials for Luna. GitHub artifacts are retention limited.

- [freeze](https://github.com/webtilians/principiodelTodo/actions/runs/50425401563)
- [live](https://github.com/webtilians/principiodelTodo/actions/runs/50425569264)
- [audit](https://github.com/webtilians/principiodelTodo/actions/runs/50426094579)
- [diagnosis](https://github.com/webtilians/principiodelTodo/actions/runs/50426215606)
