# MAM-S1.5 | From raw sessions to reference decisions

Preregistered on #364 c3b2d1b. Add files only. Synthetic research, no
production or benchmark access. Pin executable scorer, fixtures, model
prompts, tests and input digests before inference. No tuning or retries.

## Vetoes before advancing

1. Replay original S1.2 and S1.3 archives and verify both stored S1.4
   answer digests and every checked result (144 + 192). Preserve the
   original S1.4 input contract and all older unit tests. Fail closed
   before new calls if artifacts, fingerprints or any result drift.
2. Repeat those same 336 structured prompts live using the unchanged
   S1.4 reader, keeping archived priors. Compare checked selections by
   ID. Require all 336 correct with zero invalid, missed or damaged
   cases. Report raw vs checked separately. Live variability counts
   against acceptance but does not establish a code regression.
3. Independently test the new raw input path. Success on one panel
   never compensates for another. Do not rerun failed cases to pass.

## New raw path

Twelve fresh synthetic conversations, five successive sessions each.
Only raw messages and session boundaries enter the system. First session
contains mixed clauses about three real appointments, two simultaneous,
a repeated venue, a hypothetical distractor, one ambiguous detail and
an independent preference. Vary order and wording. No event inventory,
count, annotations, expected links or future turns in the model input.
Obtain extractive events with venue, weekday and time, plus verbatim
detail and preference. Derive stable IDs from evidence. Require literal
grounding. Serialize and reload state between sessions.

Test initial ambiguity, unrelated chatter, identifying evidence, competing
uncorrected evidence, and a later explicit correction including a change
of time reference. Contradictions must suspend a previous link. A correction
must replace the old assignment. Use unique evidence from the update to
guard a proposed link. Track raw and checked results separately, and
replay each event withdrawal from clean state with five ledger rebuilds.
Preserve the other events, pending detail and neighbor where applicable.

Require exact inventory and both spans in 12/12 conversations, no
fabricated events and all 60 checked states correct (36 pending and
24 resolved). Wrong or malformed extractions fail the entire trajectory.
Require zero invalid decisions, misses, damage or rebuild drift. Report
end-to-end trajectories, not just conditional accuracy. No claim about
arbitrary multi-session retrieval, real data or physical erasure.

Use gpt-5.6-luna temperature zero, two workers per job, no retries.
Budget 336 structured calls (256 output tokens each), 12 extraction
calls (768), 60 reference calls (256). Archive outputs, tokens and
elapsed time. Transport failure is incomplete. Even a pass requires
independent confirmation before integration.
