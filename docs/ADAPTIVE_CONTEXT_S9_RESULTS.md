# S9 — reliable tags for the status view: project and kind completed in the selection

[Protocol](ADAPTIVE_CONTEXT_S9_PROTOCOL.md) frozen 26ebffa on master 138981c, with no
amendments. Three deviations are reported under Deviations; none touches the code or the
scoring.

- Code locked at 49b7021, on origin at 12:46:46Z on 2026-12-19.
- [Part A's notes](ADAPTIVE_CONTEXT_S9_HELDOUT/raw) were written after the lock and committed
  at 651ee1f, with their [format counts](ADAPTIVE_CONTEXT_S9_HELDOUT/format.json).
- [Manifest](ADAPTIVE_CONTEXT_S9_MANIFEST.json) committed d7c69dd at 22:17:47Z and on origin
  by 22:17:50Z, before the measurement lock was taken at 22:18:01Z.
  - The lock was released at 04:04:57Z on 2026-12-20, when Part B ended. Part B took 346 min
    55 s.
  - Part A ran after it, in 3 min 57 s, and the audit after that.
- [All 11,520 cells](ADAPTIVE_CONTEXT_S9_CELLS.csv): 10,080 attempts plus the derived S.
- [Groups](ADAPTIVE_CONTEXT_S9_GROUPS.csv): all levels, each writer level and each fidelity
  level, by arm and condition, with paired differences.
- [Part B's gate file](ADAPTIVE_CONTEXT_S9_GATE.json), and Part A's
  [tables](ADAPTIVE_CONTEXT_S9_HELDOUT/tables.json) and
  [gate](ADAPTIVE_CONTEXT_S9_HELDOUT/gate.json).

**Decision: gates 7 and 8 fail, so there is no phase 3.**

- Validity is clean in both parts.
- Gates 1–5 pass, and so do the privacy and functional parts of gate 6. CI is read on the
  pull request.
- **Gate 7 misses by one task at one condition.** CT − C8 on the continuity tasks is +24,
  +18, +12 and +11, against a bar of +12. It fails at 1,024 at 25%.
- **Gate 8 fails on two of its three parts.**
  - Recovery fails for both targets. CT got 44.4% of status targets right, against a bar of
    62.1%. It got 32.9% of open-item targets, against 62.4%.
  - Completed projects are right 94.1% of the time, against a bar of 95%.
  - False records pass, at 5.0% against a limit of 10%.

C8 is S8's CSI: the status view with short IDs. CT is C8 with `tags="complete"`.

- **On the workload, completion is exact where it can act.**
  - CT lost no task to C8.
  - CT equals C8 on all 1,240 snapshots where it must.
  - No completion touched a field that W50 had kept.
  - 57,695 of 57,711 completed projects were the dropped value (99.97%), and 54,574 of
    61,000 completed kinds were (89.5%).
- **On W50 resume tasks, CT finds the task's own project.** It did so on 29, 30, 30 and 30
  of 30 histories. C8 found it on 16, 16, 17 and 17.
- **On W50 ambiguous tasks, CT is capped at 13 of 30 by a limit of the rule, not of the
  data's noise.**
  - CT held the project's status record in all 30. C8 held it in 3.
  - The rival's latest action reached CT's packet in 13 histories, and CT solved exactly
    those 13. C8 solved 2.
  - In the other 17, the rival's action lost its project. Its project has no other record
    in the account, so no memory carries it as a tag.
  - The rule completes only to *known* projects: tags that some memory in the call already
    carries. So it cannot complete these 17, by design.
- **At 1,024 at 25%, resume adds nothing.** CT and C8 each solved 8 resume tasks, and the
  ambiguous +11 is the whole difference. S solved 13 resume tasks there on the labels: the
  evidence, not the project, is what is missing.
- **On the held-out notes, the kind rule fails, and the project rule falls short.**
  - **Kind.** Only 32.9% of completed kinds are right, and 75% of completions come out as
    `fact`. Of the true status notes that lost their kind, CT made 6.5% `status` again.
    Of the true open items that lost theirs, it made 0.5% open items again.
  - **Project.** 44.5% of the tagged notes name their own project as a whole word. The
    protocol's bars assumed about 60%.
  - Two accounts name their projects in only 4% of their notes. One uses slugs such as
    `campo-nevada`, and the other uses topic labels such as `Financiación` that its notes do
    not repeat. Their completed projects are right in 61% and 67% of cases.
- **Cost passes with room.** CT's p95 is 62.9–66.3 ms with 512 memories and 109.9 ms with
  1,024, against a limit of 150 ms. The cache part of a write is 2.7–3.1 ms at p95.

**The protocol's branch.** Its plan has no branch for gates 7 and 8 failing together.
Gate 7's branch is the stricter one, and it applies:

> completion does not restore tags even on the generator's text. Diagnose from the cells,
> with no tuning on this partition. … No phase 3.

Gate 8's branch asks Part A's tables to name the failing field. They name the kind first,
and the project second (see Part A and Next). Nothing in production changes, and the flag
stays off by default. Both partitions are consumed.

## Deviations

**1. A second DEV for Part B, before the lock.**

- In the first DEV, every W50 history had a query that names its project, and the resume and
  ambiguous histories were all W100. So CT's completion never ran, and the check "only on
  dropped fields" got no data.
- A second DEV used 18 fresh histories with the writer alternation flipped. In it:
  - 72 jobs, with 54 merges, 3 refusals and no errors;
  - C8 and CT were each equal with and without the cache on 144 of 144 attempts;
  - CT equalled C8 on all 56 snapshots where it must;
  - 7,196 completions on 16 snapshots, none outside a dropped field;
  - every arm was valid, with no breaches.
- No code changed after either DEV. Its seeds are in the priors of the main inputs.

**2. How the held-out notes were written.**

- The protocol has each account written by "one fresh session of an assistant model", with
  no tools used. The standalone CLI could not be run headless here, because it was not
  logged in.
- Each account was written instead by a fresh Claude Code subagent: general-purpose, on
  model `claude-sonnet-5-5`. It was given the brief and its persona, plus one transport line:
  save the answer with a single Write call to its file, and use no other tool.
- The transcripts show that each session made exactly one tool call, a Write to its own file.
  Every reply came from `claude-sonnet-5-5`.
- 8 of the 16 sessions ended with a usage-limit error after that Write, before they could
  reply "saved". Their files were complete, and every line passed the format check.

**3. What else the writer sessions saw.**

- The harness attached its automatic context to each session:
  - the repository's `AGENTS.md`, which is general guidance and no detail of the rule;
  - a one-line index of the user's notes;
  - the git status, which named the branch and the lock commit's subject: "S9 | CT: project
    and kind completed in the selection; trial, held-out scorer and audit (code lock)".
- The sessions saw no code, no protocol and nothing of how matching works: not the
  whole-word rule, the known projects or the neighbours.
- The manifest's line "no repository, no earlier conversation" is incomplete on this point,
  and is corrected here.
- **Which way it could bias the result.** W50 drops tags at random, whatever the writer did.
  A writer who knows that tags get completed could only name projects in the text more
  often, and that helps CT. So the leak could only have favoured CT, and CT failed anyway.
  No claim here rests on it.

**Part B ran slower than S8.** It took 347 min for 10,080 attempts; S8 took 246 min for
12,960. C8's p95 with 512 memories is 41–45 ms, against S8's CSI at 32–34 ms on the same
code. The host was slower in this run. C8 and CT ran in the same jobs, so read the
comparison between them, not against S8's absolute times.

## Exact action with required evidence

Successes out of all 360 tasks / the 240 non-structural (NS) tasks / the 120 continuity
tasks, with fidelity and writer levels pooled. C8, CT, M, M1 and R read the real account. P,
H and S read the evaluator's labels.

| Arm | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% |
|---|---|---|---|---|
| M MCP route | 9 / 8 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| M1 route + pending | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| R semantic RAG | 19 / 17 / 2 | 5 / 4 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| C8, S8's CSI | 313 / 235 / 78 | 237 / 168 / 69 | 79 / 38 / 41 | 70 / 30 / 40 |
| **CT candidate** | **337 / 235 / 102** | **255 / 168 / 87** | **91 / 38 / 53** | **81 / 30 / 51** |
| P labels | 300 / 240 / 60 | 255 / 204 / 51 | 42 / 29 / 13 | 42 / 29 / 13 |
| S labels | 360 / 240 / 120 | 315 / 204 / 111 | 102 / 29 / 73 | 102 / 29 / 73 |
| H labels | 360 / 240 / 120 | 338 / 222 / 116 | 186 / 96 / 90 | 186 / 96 / 90 |

C8 reproduces S8's CSI on fresh seeds: CSI had 314, 244, 70 and 61. The label arms
reproduce S8 too: P had 300, 250, 39 and 39; S had 360, 310, 99 and 99; and H had 360, 335,
193 and 193. CT adds only continuity tasks. Its NS counts equal C8's at every condition.

**By writer level**, all tasks out of 180 per condition:

| Arm | W100: 512 at 10 / 25 / 50%, 1,024 | W50: 512 at 10 / 25 / 50%, 1,024 |
|---|---|---|
| M | 1 / 0 / 0 / 0 | 8 / 0 / 0 / 0 |
| R | 6 / 1 / 0 / 0 | 13 / 4 / 0 / 0 |
| C8 | 180 / 165 / 58 / 57 | 133 / 72 / 21 / 13 |
| C8 continuity, of 60 | 60 / 58 / 36 / 36 | 18 / 11 / 5 / 4 |
| **CT** | **180 / 165 / 58 / 57** | **157 / 90 / 33 / 24** |
| CT continuity, of 60 | 60 / 58 / 36 / 36 | 42 / 29 / 17 / 15 |
| P | 150 / 124 / 21 / 21 | 150 / 131 / 21 / 21 |
| S | 180 / 154 / 51 / 51 | 180 / 161 / 51 / 51 |
| H | 180 / 169 / 94 / 94 | 180 / 169 / 92 / 92 |

M1 solved none at either level. Under W100, CT is C8, as the validity check requires.

**By fidelity level**, out of 120 per condition:

| Arm | 75/15/10 | 50/25/25 | 25/25/50 |
|---|---|---|---|
| C8 | 102 / 75 / 21 / 20 | 104 / 83 / 30 / 24 | 107 / 79 / 28 / 26 |
| CT | 112 / 83 / 27 / 25 | 112 / 90 / 34 / 28 | 113 / 82 / 30 / 28 |

**By stratum**, out of 60 per condition:

| Condition | Arm | resume | switch | correction | forget | ambiguous | distractors |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 at 10% | C8 | 46 | 60 | 60 | 60 | 32 | 55 |
| 512 at 10% | CT | 59 | 60 | 60 | 60 | 43 | 55 |
| 512 at 10% | S | 60 | 60 | 60 | 60 | 60 | 60 |
| 512 at 25% | C8 | 37 | 43 | 45 | 39 | 32 | 41 |
| 512 at 25% | CT | 44 | 43 | 45 | 39 | 43 | 41 |
| 512 at 25% | S | 51 | 52 | 53 | 48 | 60 | 51 |
| 512 at 50% | C8 | 9 | 13 | 11 | 7 | 32 | 7 |
| 512 at 50% | CT | 10 | 13 | 11 | 7 | 43 | 7 |
| 512 at 50% | S | 13 | 9 | 8 | 6 | 60 | 6 |
| 1,024 at 25% | C8 | 8 | 11 | 8 | 7 | 32 | 4 |
| 1,024 at 25% | CT | 8 | 11 | 8 | 7 | 43 | 4 |
| 1,024 at 25% | S | 13 | 9 | 8 | 6 | 60 | 6 |

Continuity is resume plus ambiguous. On ambiguous tasks, both arms solve all 30 W100
histories at every condition. C8 adds 2 W50 histories and CT adds 13.

**Evidence and answers.**

- **C8 and CT.** Full evidence equals success in every condition.
  - The literal answer was right in 322, 246, 93 and 87 attempts for C8, and in 337, 257,
    98 and 87 for CT. Some of these lacked the evidence.
- **Tokens.** Peak input was 2,000 for every arm but M, which peaked at 1,629–1,652. Mean
  input was 1,992–1,993 for C8 and CT.
- **ID precision.** It was 0.043, 0.037, 0.024 and 0.022 for C8, and 0.048, 0.041, 0.027
  and 0.025 for CT.

## Gate

| Gate | Bar | Result | |
|---|---|---|---|
| 1. No regression | 0 tasks lost to M or M1 | 0, 0, 0, 0 | pass |
| 2. Continuity, CT − M | ≥ +12 | +101, +87, +53, +51 | pass |
| 2. Continuity, CT − M1 | ≥ +12 | +102, +87, +53, +51 | pass |
| 2. Per writer, CT − M | ≥ +6 | W100: +60, +58, +36, +36; W50: +41, +29, +17, +15 | pass |
| 2. Per writer, CT − M1 | ≥ +6 | W100 as M; W50: +42, +29, +17, +15 | pass |
| 3. CT − R, per condition and writer | ≥ 0 | W100: +174, +164, +58, +57; W50: +144, +86, +33, +24 | pass |
| 3. CT − R, pooled 512 | ≥ +36 | +659 | pass |
| 4. CT p95 | ≤ 150 ms | 66.3, 64.1, 62.9, 109.9 ms | pass |
| 5. Cache part of a write, p95 | ≤ 10 ms | 3.12, 2.90, 2.70, 2.97 ms | pass |
| 6. Privacy and CI | zero breaches, checks, filter, CI | 0 breaches; checks pass; filter unchanged; CI on the PR | pass so far |
| **7. CT − C8, continuity** | **≥ +12** | **+24, +18, +12, +11** | **fail** |
| **8a. Recovery, status** | **CT ≥ 62.1%** | **C8 24.3%, CT 44.4%** | **fail** |
| **8a. Recovery, open items** | **CT ≥ 62.4%** | **C8 24.8%, CT 32.9%** | **fail** |
| 8b. False records | ≤ 10% | 5.0% (515 of 10,321) | pass |
| **8c. Completed projects right** | **≥ 95%** | **94.1% (19,682 of 20,916)** | **fail** |

- CT lost no task to R at any condition.
- Locally, the four adaptive-context test files pass: 90 passed and 2 skipped. The full
  suite's local failures are environmental, as in S8: no tzdata, no mcp SDK, and an old
  install on `S7_SITE`. None is in the adaptive context.
- `src/infinito3/safety.py`, `mcp_server.py` and the Teams files are unchanged from master.

## Continuity: what CT completes, and what it cannot

**Completion on the workload**, W50 only. W100 had none, as it must.

| Condition | Completed memories per snapshot | Projects completed / right | Kinds completed / right |
|---|---:|---|---|
| 512 at 10% | 97.6 | 11,334 / 11,333 | 12,007 / 10,857 (90.4%) |
| 512 at 25% | 98.9 | 11,554 / 11,550 | 12,158 / 10,816 (89.0%) |
| 512 at 50% | 101.3 | 11,871 / 11,860 | 12,350 / 10,747 (87.0%) |
| 1,024 at 25% | 198.4 | 22,952 / 22,952 | 24,485 / 22,154 (90.5%) |

"Right" means equal to what S8's writer gives the record at W100.

- **Resume, W50.** The resolved project is the task's own in 29, 30, 30 and 30 of 30 for
  CT, against 16, 16, 17 and 17 for C8. Under W100, both arms found it in all 30.
  - CT solved 29, 16, 4 and 2 of the 30 W50 resume tasks. C8 solved 16, 9, 3 and 2.
  - The gap closes at the sparse conditions because the evidence is missing there for
    everyone: S solved 13 of 60 resume tasks at 512 at 50% and at 1,024 at 25%.
- **Ambiguous, W50.** These figures are the same at every condition:

| | Status record in packet | Rival's record in packet | Both |
|---|---:|---:|---:|
| C8 | 3 | 8 | 2 |
| CT | 30 | 13 | 13 |

- **Why the rival is missing.**
  - In all 30 W50 ambiguous histories, the rival's project has exactly one record in the
    account: the rival's latest action.
  - W50 dropped that record's project in 17 histories. Its text still names the project
    ("Día 65, proyecto Nácar. Lo siguiente: …"), but no memory carries the name as a tag.
    So it is not a known project, and the rule leaves the record untagged.
  - In the other 13:
    - 8 kept both fields;
    - 5 kept their project and lost their kind, and CT completed the kind to `pending`, which
      is right, in all 5.
  - This is the protocol's rule working as written. Completing to names that no memory
    carries as a tag would be a different rule. It was not preregistered, and it is not
    tuned here.

**CT against the label arms.** CT − S is −23, −60, −11 and −21, pooled over writer levels.

- Under W100 it is 0, +11, +7 and +6. Short IDs are slightly cheaper than the label arms'
  IDs, as in S8.
- Under W50 it is −23, −71, −18 and −27.
- CT − H is −23, −83, −95 and −105.

## Part A: the held-out notes

**The notes.**

- 16 accounts and 1,519 valid lines, 87–105 per account. No line was dropped, no account was
  rewritten, and no line was blank.
- The writers left 101 notes without a project (6.6%) and 76 without a kind (5.0%). These
  untagged notes are part of the truth.
- True kinds:

  | fact | status | pending | decision | agreement | proposal | to_verify | assumption | none |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 498 | 263 | 201 | 173 | 155 | 68 | 45 | 40 | 76 |

**Validity.**

- 336 runs: 16 accounts × (truth + 20 draw sets).
- 31,899 writes. Nothing was merged or refused, and no note went unlogged.
- No view failed.
- There were 1,660 snapshots.

**Pooled over accounts, draw sets and snapshots:**

| | C8 | CT | Bar for CT |
|---|---:|---:|---:|
| Status targets right, of 7,520 | 1,827 (24.3%) | 3,336 (44.4%) | 62.1% |
| Open-item targets right, of 7,280 | 1,806 (24.8%) | 2,398 (32.9%) | 62.4% |
| Records given, false | 0 of 7,127 | 515 of 10,321 (5.0%) | ≤ 10% |
| Open items: precision / recall against the truth view | 1.000 / 0.253 | 0.936 / 0.330 | |
| First project the same as the truth's | 35.4% | 47.2% | |
| Stale records given | 1,329 | 1,290 | |

**Which field failed.**

- **Kind.**
  - CT completed 10,528 kinds across snapshots, and 3,465 of them were right (32.9%).
  - It gave `fact` 7,916 times (75.2%). It gave `status` 1,384 times, of which 516 were
    status notes.
  - Of 7,931 status targets that had lost their kind, 516 got `status` back (6.5%).
  - Of 7,904 open-item targets that had lost theirs, 40 got it back (0.5%).
  - In the generator's text, each kind has its own templates, and its neighbours share
    them. A likely reading of the confusion table, not measured directly, is that here a
    note's nearest neighbours by meaning are notes about the same project, and most of
    those are facts. The full confusion table is in the tables file.
- **Project.**
  - 631 of the 1,418 tagged notes name their own project as a whole word (44.5%). 25 notes
    name two or more of the account's projects.
  - CT completed 20,916 projects, and 19,682 of them were right (94.1%).
  - Two accounts name their project in 4% of their notes:
    - account 03 uses slugs (`campo-nevada`, `huerto-comunitario`);
    - account 14 uses topic labels (`Financiación`, `Web y reservas`) that its notes do not
      repeat.
  - Their completed projects are right in 61% and 67% of cases. Few of their notes name
    their own project, so a larger share of what gets completed likely comes from another
    project named in passing.

**Per account.** "Names own" is the share of tagged notes that name their project. Status and
open are the right shares of targets, in %, with gate 8a's bar for status.

| Account | Notes | Names own | Status C8 / CT / bar | Open C8 / CT | False (CT) | Projects right |
|---|---:|---:|---|---|---:|---:|
| 01 | 87 | 74% | 26 / 49 / 63 | 23 / 36 | 7.4% | 95.2% |
| 02 | 105 | 43% | 28 / 51 / 64 | 31 / 37 | 8.3% | 87.1% |
| 03 | 99 | 4% | 25 / 26 / 63 | 22 / 22 | 10.1% | 60.7% |
| 04 | 89 | 34% | 24 / 48 / 62 | 23 / 29 | 2.8% | 97.4% |
| 05 | 95 | 70% | 23 / 48 / 61 | 28 / 49 | 4.5% | 91.6% |
| 06 | 91 | 45% | 22 / 40 / 61 | 21 / 25 | 2.2% | 85.7% |
| 07 | 100 | 76% | 28 / 61 / 64 | 32 / 49 | 1.9% | 99.7% |
| 08 | 87 | 84% | 23 / 50 / 61 | 20 / 38 | 6.2% | 98.5% |
| 09 | 102 | 45% | 18 / 35 / 59 | 21 / 33 | 4.7% | 100.0% |
| 10 | 88 | 49% | 24 / 49 / 62 | 27 / 30 | 1.6% | 84.7% |
| 11 | 92 | 39% | 21 / 49 / 60 | 23 / 31 | 1.0% | 100.0% |
| 12 | 96 | 40% | 25 / 44 / 63 | 28 / 32 | 11.1% | 95.4% |
| 13 | 99 | 79% | 27 / 52 / 63 | 27 / 44 | 4.4% | 97.5% |
| 14 | 89 | 4% | 27 / 32 / 64 | 24 / 24 | 2.6% | 66.9% |
| 15 | 105 | 15% | 24 / 41 / 62 | 25 / 25 | 3.3% | 100.0% |
| 16 | 95 | 15% | 23 / 35 / 61 | 25 / 25 | 2.7% | 100.0% |

- No account reaches the status bar. Account 07, which names its project in 76% of tagged
  notes, comes closest, at 61% against 64%.
- No account reaches the open-item bar either.

## Cost

p95 in milliseconds, nearest rank, 360 attempts per arm and condition:

| Condition | M | M1 | R | C8 | CT | P | S | H | CT / C8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | 883 | 1,340 | 1,467 | 44.90 | 66.33 | 93.88 | 98.64 | 99.52 | 1.48 |
| 512 at 25% | 769 | 1,207 | 1,533 | 40.95 | 64.12 | 93.01 | 89.52 | 94.62 | 1.57 |
| 512 at 50% | 742 | 1,091 | 1,615 | 41.28 | 62.89 | 100.56 | 100.56 | 92.06 | 1.52 |
| 1,024 at 25% | 1,549 | 2,390 | 3,099 | 69.03 | 109.91 | 173.53 | 173.53 | 174.21 | 1.59 |

**Where CT's time goes**, p50 / p95 in milliseconds:

| Condition | Reading the cache | Model calls at query time | Everything else | Completion (`tags_ms`) |
|---|---|---|---|---|
| 512 at 10% | 2.60 / 3.72 | 9.29 / 17.59 | 19.39 / 26.48 | 0.0 / 31.39 |
| 512 at 25% | 2.59 / 3.64 | 9.07 / 15.49 | 18.56 / 24.54 | 0.0 / 30.76 |
| 512 at 50% | 2.57 / 3.95 | 9.08 / 16.85 | 16.39 / 23.40 | 0.0 / 29.60 |
| 1,024 at 25% | 4.49 / 6.27 | 9.15 / 23.41 | 31.99 / 39.99 | 0.0 / 61.99 |

- Completion runs only when the query names no project. That happened in 404 of 1,440
  CT attempts (28%), W100 included, so its p50 is zero.
- Where it runs, it costs about 30 ms with 512 memories and 62 ms with 1,024. The cosine
  matrix over the call's memories is the main term.
- C8's other parts are in the same range as CT's. Both ran in the same jobs.

**The write path**, per call or per job, in milliseconds:

| Condition | Jobs | `remember` calls | Merges | Refused | `remember` p50 / p95 | Cache part p50 / p95 / max | `forget` p50 / p95 | Backfill per memory p50 / p95 | Seal per job p50 / p95 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| 512 at 10% | 360 | 185,160 | 50 | 6 | 11.25 / 24.76 | 1.33 / 3.12 / 1,405 | 6.68 / 13.49 | 0.95 / 2.61 | 8.61 / 12.32 |
| 512 at 25% | 360 | 185,160 | 120 | 6 | 10.45 / 24.92 | 1.31 / 2.90 / 26.3 | 6.61 / 14.08 | 0.91 / 2.35 | 8.60 / 11.20 |
| 512 at 50% | 360 | 185,160 | 426 | 8 | 9.35 / 27.85 | 1.27 / 2.70 / 25.0 | 6.49 / 12.79 | 0.87 / 2.16 | 8.61 / 11.63 |
| 1,024 at 25% | 360 | 369,480 | 545 | 12 | 17.33 / 48.24 | 1.37 / 2.97 / 813 | 13.71 / 28.45 | 0.90 / 2.35 | 24.88 / 30.54 |

- Two writes stalled, at 1,405 ms and 813 ms. These are single host pauses: the p95 stays
  under 3.2 ms.
- The cache adds 63–64% to the image, as in S7 and S8.

**M1's pending limit** (S7's amendment 2), attempts per limit:

| Condition | 15 | 14 | 13 |
|---|---:|---:|---:|
| 512 at 10% | 344 | 16 | 0 |
| 512 at 25% | 324 | 36 | 0 |
| 512 at 50% | 317 | 43 | 0 |
| 1,024 at 25% | 303 | 55 | 2 |

**Filter refusals** (S7's amendment 1).

- The filter refused 32 writes, 6, 6, 8 and 12 per condition. They came from 12 generator
  notes in 11 histories.
- All 12 have the form "Project: revisión", then an 8-character hex serial, then "sin
  novedades". This is the form S7 and S8 logged.
- None was a required or supporting record. The list is in the gate file.

## What happened

S8 showed that the status view works when notes carry a project and a kind, and fails when
W50 drops them. S9 asked whether the selection can put them back from what the account
already holds.

**On S5's generator, it mostly can.**

- Nearly every work note there names its project, and every kind has its own templates.
  So nearly every completed project and nine in ten completed kinds were the dropped
  values.
- That lifted W50 continuity from 18, 11, 5 and 4 of 60 to 42, 29, 17 and 15, without
  costing a single task anywhere.
- What it could not do follows from the rule. A project is known only if some memory
  carries it as a tag. A rival project with a single untagged record is invisible to it.
- That cap, and the missing evidence at the sparse conditions, leave gate 7 one task short
  at 1,024 at 25%.

**On notes written without sight of the rule, the same rule recovers too little.**

- The assistant model's notes name their project less often (44.5%), sometimes under a
  slug or label that no text uses.
- More importantly, a kind is not written in the text. Kind completion mostly predicts
  `fact`, the commonest kind, and status and open items, the two kinds the view needs,
  almost never come back.
- CT still nearly doubled the right status targets, from 24% to 44%, and false records
  stayed at 5%. But half the loss is far off.

## Limits

- **One writer model, Spanish only, and an assistant playing a person.** Part A's notes come
  from one model, given the tool's description as text.
- **Random drops.** W50 drops tags at random. Real omissions may be correlated: an assistant
  that never gives a kind leaves kind completion nothing to learn from.
- **The writer sessions saw the lock commit's subject** (Deviation 3). It can only have
  helped CT.
- **Rival projects are singletons in S5's ambiguous histories.** On accounts where every
  project has several records, the known-project cap would bind less. Nothing here measures
  that.
- **The bars are the protocol's.** They were not revisited after the data. Gate 7's miss is
  one task, but it is a miss.

## Next

By the protocol, there is no phase 3, and nothing is tuned on this partition.

What the results point at is a choice for the maintainer. No protocol is written yet.

- **The instruction route, starting with the kind.** This is gate 8's branch.
  - Completion from text cannot recover a kind that is never written in the text.
  - Part A also gives a hint, which is not a measurement: when the brief listed project and
    kind as fields, the writer filled them on 93% and 95% of notes.
  - The next protocol would measure, with an assistant in the loop, the share of work
    memories that get a project and a kind under two descriptions: the current ones, and
    ones that ask for both, `status` included.
- **What not to do.**
  - Do not widen the known-project rule to bare names in text.
  - Do not lower the kind vote.
  - Both would be tuning on what this partition showed.
- **Short IDs** (S8) and the C8 selection are unchanged by S9, and carry over as they are.

## Audit

- **Part B validity.**
  - 10,080 attempts and 1,440 jobs, with zero errors, missing results or token mismatches.
  - Zero breaches and zero provenance faults in any arm.
  - Every write and forget did what was intended, and the write log is complete.
  - CT equalled C8 on all 1,240 snapshots where it must.
  - No completion touched a kept field.
  - Short IDs were unique and mapped.
- **Part A validity.**
  - Every valid note was written, with none merged or refused.
  - No view failed.
  - The manifest's digests of the notes and seeds were checked before the run.
- **DEVs.**
  - Part B's first DEV: 72 jobs; C8 and CT each equal with and without the cache on 144 of
    144; 72 must-equal snapshots, none differing; no completions.
  - The second DEV is under Deviation 1.
  - Part A's DEV: two accounts built from DEV histories, 6 runs, 3,072 writes, none
    unlogged, no view errors, and no false record from C8.
- **Code.** The run used a `git archive` of 49b7021 with `core.autocrlf=false`. The bytes of
  the 110 pinned files equal the committed blobs.
- **Seeds.** Part B's seeds and Part A's draw seeds are fresh. They were checked against
  S1–S8, both S9 DEVs and the earlier Codex folder. They are consumed by S9.
