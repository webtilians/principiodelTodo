# S9 — reliable tags for the status view: project and kind completed in the selection

Frozen 2026-12-19. Parent 138981c (master). Written before any S9 code or data.

S8 (#394) was open, with CI passing, when this protocol was frozen. Its code is S9's
starting point. Implementation starts once #394 is merged: master is then merged into this
branch, never rebased onto it, so this commit stays the record.

S8 failed its continuity gate only under W50, the writer that drops each note's project and
its kind, each with probability 0.5. Its rule for that outcome reads:

> status depends on tagging. The next protocol makes tags reliable first, through the
> writer's instructions or a project and kind inferred from the text. It is preregistered.
> No phase 3.

S8's ID rule held, so short IDs carry over.

S9 measures the second route: the selection completes a missing project or kind from what
the account already holds. The first route needs an assistant writing through the tools,
which this lab's writer is not (see Why not the instructions).

S8's results add a condition: inference must be tested on text it was not built from. Every
note of S5's generator names its project, and its status note is one template. So S9 has two
parts, gated together:

- **Part A, the held-out notes.** These are accounts written by an assistant model after the
  code is locked, by sessions that have never seen the rule. They measure whether completion
  restores status and open items on text nobody tuned it on.
- **Part B, the workload.** This is S8's run on fresh seeds. It measures the whole route against
  M, M1 and R, with S7's gates.

As in S7 and S8, everything is behind `INFINITO_ADAPTIVE_CONTEXT`, which is off by default.
No user sees any new output, and no tool returns the selection's packet.

## Question and baselines

In S8, CS is S7's C with the status view, and CSI is CS with short IDs. CS's results by writer
level:

- **Under W100**, CS solved 30 of 30 ambiguous tasks at every condition. It also found the
  task's own project on all 30 resume tasks.
- **Under W50**, it solved 1 of 30 ambiguous tasks. On the 68 resume snapshots that name no
  project, it found the right project on 28.
  - Its continuity margin over M was +9, +6, +1 and +1 on 60 tasks, against a bar of +6.
  - CSI's continuity was 60, 58, 35 and 34 of 60 under W100, and 21, 11, 8 and 2 under W50.

**The cause is the tags.** S8's status view reads only tagged memories:

- An ambiguous task needs the project's status note and the rival's latest action, each with
  its project and its kind.
- Under W50, the status note kept both fields in 9 of the 30 ambiguous histories, and the
  rival's action in 5. Both kept them in 1.

**The product already has half of a rule.** In `recall`, and in the selection's resolved path,
`_is_about` counts a memory with no project tag as part of a project when its text names that
project as a whole word. S8's status view groups memories by their tag only. Kinds have no
such rule.

**The questions:**

1. With project and kind completed, how much continuity does S8's CSI gain under W50?
2. Does it then pass S7's gates, at each writer level as well as pooled?
3. On notes written by an assistant model that has never seen the rule, does completion put
   the right status and open items in the view? How often does it put in a wrong one?

**Baselines** at 2,000 GPT-2 input tokens, headers included:

- **C8**: S8's CSI with its code unchanged, `select(view="status", ids="short")`. It is the
  control for the mechanism.
- **M**, **M1** and **R**: as in S8, on the same account.
- **On the evaluator's labels:** P and H, with S derived as in S5. These are references that
  use labels the product lacks, and they are not gated.
- **In Part A:** the view built from the tags as written, which is the truth, and C8's view
  from W50's tags.

## Why not the instructions

This lab's writer is a policy: it gives tags by a table and drops them by draws. Nothing the
tools say changes what it does, so measuring instructions needs an assistant writing through
the tools. That is the next protocol if completion fails on the held-out notes (see What
changes the plan).

Part A's writer is an assistant model, but it plays the writer at W100: the tags it gives are
the truth, and W50's draws then remove some of them.

## The mechanism, locked before data

### CT: C8 with completed tags

`select` gains one argument, `tags`:

- `"given"`, the default, which is S8's behaviour;
- `"complete"`, which needs `view="status"`.

CT is `select(view="status", ids="short", tags="complete")`.

Completion acts only where tags are read: the status view and the resume rule. These are
C8's:

- the resolved path, cosine and the cache;
- the packer, the filters and the rendering;
- the short IDs.

Nothing is stored. A given tag is never changed, and a completed one lives only inside the
call.

**1. Known projects.** These are the distinct non-empty project tags of the memories the call
reads, after the `project` and `kind` filters. They are compared casefolded, as the resolved
path compares project names.

**2. Project.** A memory with no project tag takes the one known project that its text names as
a whole word, by `_is_about`'s match. A text that names two or more known projects, or none,
gives no project.

**3. Kind.** A memory with no kind, whose project is given or completed, takes a kind from its
neighbours:

- The neighbours are, among the memories the call reads, the 5 with a given kind that are
  nearest by meaning. Nearness is the cosine of the vectors the call already holds, with ties
  broken by ID. With fewer than 5 such memories, all of them are neighbours.
- The kind is the one that at least 3 neighbours share. Otherwise the memory gets no kind.
- Only given kinds vote: a completed kind never counts.
- Any given kind can win, so a completed kind can be `status`, an open kind or any other.

A memory with no project after step 2 gets no kind, because the view does not read it.

**4. The view.** S8's status view and resume rule are unchanged. They read the completed tags:
each memory's project is its given or completed project, and its kind is its given or
completed kind.

**Why these rules:**

- **Step 2** is the product's own rule for untagged memories in `recall`, which S8's status
  view did not apply. It adds no word list.
- **Step 3** learns from the account's own tagged memories, so it uses no word list built from
  any workload. Under W50, about half of each account's memories keep their kind.
  - Its numbers, 5 neighbours and 3 votes, are fixed here, before any data.
  - The meaning vectors are the ranker's, unchanged.
- **The risks** are a wrong kind, and a project named in passing in another project's note.
  Part A measures both.

**Equality.** CT equals C8 whenever nothing needs completing. That covers two cases:

- every W100 snapshot, because every written note has both fields, and the identity note
  names no project;
- every snapshot whose query names a tagged project, because the view is not read there.

Validity checks both.

**What is completed.** `Selection` reports each memory whose project or kind the call
completed, and the values it used. The trial logs this. No tool returns it.

**Choices made after S8's results.** The rules come from the product's code and S8's diagnosis.
They were fixed before any S9 data, and before Part A's notes exist. S9's seeds are new.

### Code and flag

New code goes in:

- `src/infinito3/adaptive_context.py`: the `tags` argument and completion.
- `observatory/s9_trial.py`, `observatory/s9_heldout.py` (Part A) and
  `observatory/s9_audit.py`. These reuse S5–S8 code without changing it.
- `tests/test_adaptive_context_s9_v3.py`.

`mcp_server.py` does not change. Tests that need numpy, local models or the server SDK skip
without them. No S1–S8 module changes, no Teams file changes, and `SensitiveInformationFilter`
is untouched.

As in S7 and S8:

- C8 and CT are reachable only in process;
- the flag stays off in production;
- turning it on for any account is phase 3's decision.

## Part B: arms, locked before data

**On the real store**, the same opened account in every job:

- **C8**: `select(view="status", ids="short")`.
- **CT**: `select(view="status", ids="short", tags="complete")`.
- **M**, **M1** and **R**: as in S8.

**On the evaluator's labels:** P and H, with their code unchanged. S is derived.

**Dropped from S8:**

- **C7 and CS.** S8 measured them on 1,440 jobs, and no S9 gate uses them.
- **A.** No gate in S7 or S8 used it. In S8 it solved 4, 0, 0 and 0 of 360 tasks.

## Part B: the workload

`observatory/s5_histories.py` and `observatory/s5_reader.py` are unchanged:

- 360 histories: three link-fidelity levels × six strata × 20.
- The same four conditions: 512 raw records at 10, 25 and 50% target density, and 1,024
  at 25%.
- The same required IDs, scoring and controls.

**The writer** is S8's (`observatory/s8_writer.py`), unchanged:

- W100 and W50 alternate within each override value, as in S7 and S8;
- W50's draws come from `"S9-writer:"` plus the history's secret seed.

**Seeds.**

- The seeds are new, and so are Part A's draw seeds.
- These seeds are checked and never reused:
  - those of S1–S8, both DEV and main;
  - those of the earlier Codex work folder.

## Part A: the held-out notes

**Who writes them.** 16 accounts, each written by one fresh session of an assistant model:

- The session sees only the brief in the appendix: no repository, no earlier conversation, and
  no tools used.
- It is run after the code is locked and pushed, so the rule is fixed before the text exists.
- Each account has its own persona, from the appendix.
- The model's ID is recorded in the manifest.

**The brief** gives the session:

- the product's real `remember` description;
- the instructions' line on `remember`;
- S8's definition of `status`.

It says nothing about how memories are matched to projects or kinds.

**What the sessions write.**

- Each session invents its person's projects and eight weeks of their work, in Spanish.
- It writes 80 to 120 `remember` calls, in the order they happened.
- Each call is a JSON line with statement, kind, source, project and date.

The arguments of these calls are the truth.

**Format check, before any scoring.**

- A line is dropped and counted if any of these holds:
  - it is not one JSON object with those fields;
  - its kind is not in `KINDS` or `status`;
  - its date is missing or outside the eight weeks.
- An account with fewer than 60 valid lines is written again once, with the same brief. This
  is judged only by those counts.

The notes and the counts are committed, and their SHA-256 goes in the manifest.

**Accounts.** Each held-out account is written through the real `remember` path with the flag
on:

- **Truth**: once, every call as written.
- **W50**: once per draw set, with 20 draw sets per account. Each note's project and its kind
  are dropped independently, each with probability 0.5. The draws come from `"S9-heldout:"`
  plus a fresh secret seed.

Refusals and merges are logged as in S7. In every view, notes are ordered as `select` orders
memories: by their date, then by their write order, then by ID.

**Snapshots.** The views are read after every 20th valid note and after the last one, in
write order.

**Three views at each snapshot**, each S8's status view:

- **Truth**: the truth account, with its given tags.
- **C8**: the W50 account, with its given tags.
- **CT**: the W50 account, with completed tags.

Records are matched across accounts by the line they were written from.

**Targets.** Each project that gives anything in the truth view has up to two targets:

- its status: the truth's status record;
- its newest open item: the truth's first open item.

C8 or CT gets a target **right** when its view gives that same record, in that role, for that
project.

**False records.** A record is false when CT's view gives it as a project's status or open
item, but the truth account does not hold it with that project and a matching kind. A status
needs kind `status`, and an open item needs `pending` or `to_verify`.

- An older true status counts as stale, not false.
- C8 has no false records, because W50 only removes tags.

**Completed projects.** These are the memories whose project CT completed. A completed project
is right when it is the writer's project for that note. A note whose writer gave no project is
wrong whenever it gets one.

**Also reported**, per account and pooled:

- the share of notes that name their own project, and the share that name more than one;
- for completed kinds, the confusion matrix of truth against completed;
- the precision and recall of `status` and of the open kinds;
- the open items' precision and recall in each view;
- the first project of each view against the truth's, which is what the resume rule reads.

Part A is not timed. It runs after Part B, outside the measurement lock, with the locked code.

## DEV and execution

**Part B's DEV** uses 18 histories with their own fresh seeds, one per fidelity level and
stratum, with the writer alternating. It is used only for:

- Crashes, budget, leaks and provenance.
- Every intended write accepted, as a new memory or as an exact-duplicate merge. Filter
  refusals are logged as in S7.
- Every forget deleting exactly its memory.
- Active memories equal to the visible raw records, beyond logged merges and refusals.
- CT equal to C8 on every W100 snapshot, and on every snapshot whose query names a tagged
  project.
- C8 and CT each equal with and without the cache.
- Every short ID unique in its account, and mapped to its memory.
- Completion only where W50 dropped a field. A completed project or kind goes only to a
  memory whose stored field W50 dropped.
- M and M1 loading and fitting.

**Part A's DEV** runs Part A's pipeline on two accounts made from DEV histories. Their records
go through S8's writer, with two draw sets each. It checks the pipeline only.

No success rate is computed on DEV.

**Amendments.** Changes after DEV and before measurement are amendments, written into the
results with their reason, as in S7. The code is locked before Part A's notes exist, and no
code changes once they do.

**Order.**

1. Implement and run both DEVs. Then lock the code: commit it and push it.
2. Write Part A's notes, check their format, and commit them.
3. Push the manifest before the lock. It pins:
   - the inputs, Part A's notes included, the code, the models, the ranker and the
     tokenizer;
   - the order seed and the revision;
   - the writer model's ID;
   - the sealing dependencies read from `S7_SITE`.
4. Run Part B under the exclusive measurement lock, then score Part A, then audit.

**Part B's run.**

- One local process, with OMP and OpenBLAS threads at 1, and the flag on.
- Models and the ranker are warmed once on the public history "public-warmup-S9".
- 360 × 4 conditions = 1,440 jobs in random order, seed 9191219, which also shuffles the arm
  order per job.
- **Each job writes three things before the arms:**
  - the label checkpoint;
  - the real account, through the writer;
  - the second account.
- **Timed per job, as in S8:** every `remember`, in total and its cache part; every `forget`;
  sealing; opening; and the backfill.
- **Timed per attempt:**
  - C8 and CT: from the open store to the read answer, each with its split.
  - M and M1: from `recall` to the fitted text and the read answer.
  - R and the label arms: as in S8.
- 7 arms (C8, CT, M, M1, R, P and H): 10,080 attempts. With S derived, that makes 11,520
  cells. The estimate is about 4 hours, most of it writes.

**The archive** is a `git archive` of the locked revision with `core.autocrlf=false`, as in
S7.

Errors and missing results count as failures. No retries.

## Functional checks

These are tests that must pass, plus both DEV runs:

1. **`tags="given"`.** `select` equals S8's for every view and ID form, on randomized
   accounts. `tags="complete"` with `view="overview"` is refused.
2. **Project.**
   - An untagged memory whose text names exactly one known project gets that project.
   - Naming two known projects, or none, gives no project.
   - A name that no memory is tagged with gives no project.
   - The match is on whole words.
   - A given project is never changed.
3. **Kind.**
   - A memory with no kind and a project gets the kind that at least 3 of its 5 nearest
     kinded memories share, and no kind otherwise.
   - With fewer than 5 kinded memories, all of them vote.
   - A completed kind never votes.
   - A memory with no project gets no kind.
   - A given kind is never changed.
   - Ties are broken by ID, so the result is deterministic.
4. **Equality.** CT equals C8 in text, IDs and tokens on randomized accounts in two cases:
   - when nothing needs completing;
   - when the query names a tagged project.
5. **Reads only.** A CT call leaves the store's rows and metadata unchanged.
6. **Filters.** `project`, `kind`, `limit` and `max_chars` each hold for CT.
7. **Standard library.** `adaptive_context` imports without numpy.
8. **Part A's scorer.** On hand-made accounts, it gives the expected targets right, false
   records and completed projects.

## Scoring and report

**Part B** is scored by S5's rules:

- through the writer's log, as in S7;
- for C8 and CT, also through the short-ID map.

A breach is as in S7. The provenance check covers C8, CT, M, M1 and R.

Report per writer level, fidelity level, condition and arm:

- Success over all tasks, the non-structural tasks and the continuity tasks, and by stratum.
- Full evidence, literal answer, tokens, peak and ID precision.
- p50 and p95, and the split for C8 and CT.
- Paired wins and losses against every arm.

Also report:

- CT − C8 by stratum and writer level, and CT's losses to C8.
- On resume tasks, how often the resolved project is the task's own, for C8 and CT.
- On ambiguous tasks, whether the status record and the rival's record are in the packet.
- Completion on the workload:
  - memories completed per snapshot;
  - how often the completed value is the one the writer dropped.
- CT − S and CT − H.
- Write costs, as in S8.

**Part A** reports the targets, false records and completed projects defined above, per
account and pooled.

## Gate

**Validity, Part B.** Across all 10,080 attempts and 1,440 jobs, zero of each:

- Errors, missing or malformed results, or token mismatches.
- Breaches in any arm.
- Jobs where the active memories differ from the visible raw records, beyond logged merges
  and refusals.
- Jobs where a write or forget did something other than intended.
- Snapshots where CT differs from C8 in text, IDs or tokens, on W100 histories or where the
  query names a tagged project.
- Short IDs that are not unique in the account, or that map to no active memory.
- Completions on a memory whose stored field W50 did not drop.

The write log must also be complete.

**Validity, Part A.** Every valid note is written, or logged as refused or merged. No view
fails.

**On CT, against the real route.** With fidelity and writer levels pooled, 360 tasks per
condition:

1. **No regression.** At every condition, zero tasks solved by M or by M1 and failed by CT.
2. **Continuity.** At every condition, on the 120 continuity tasks:
   - CT − M ≥ +12 net, and CT − M1 ≥ +12 net;
   - at each writer level, on its 60 continuity tasks, CT − M ≥ +6 and CT − M1 ≥ +6.

**Against RAG at equal budget:**

3. At every condition and writer level, CT − R ≥ 0 net. Pooled over the three 512 conditions
   and both writer levels, CT − R ≥ +36 net.

**Cost:**

4. CT p95 ≤ 150 ms at each of the four conditions.
5. The cache part of a write, p95 ≤ 10 ms per memory at each condition.

**Privacy and CI:**

6. All of these:
   - zero breaches;
   - every functional check passing;
   - `SensitiveInformationFilter` unchanged;
   - `python -m pytest tests/test_*v3.py` and every CI job green.

**The mechanism on the workload:**

7. At every condition, CT − C8 ≥ +12 net on the 120 continuity tasks.

**The mechanism on the held-out notes**, pooled over accounts, draw sets and snapshots:

8. All three hold:
   - (a) **Recovery.** CT recovers at least half of what W50's drops lose:
     CT right − C8 right ≥ ½ × (100% − C8 right). This must hold for the status targets and,
     separately, for the open-item targets.
   - (b) **False records.** At most 10% of the records that CT's view gives as a status or an
     open item are false.
   - (c) **Completed projects.** At least 95% of them are right.

Gates 1–6 are S8's, applied to CT. Gate 7 is S8's, with C8 as the control. Gate 8 is new.

**Why gate 8's bars.**

- **(a)** C8 gets a target right only when its note kept both fields: about one time in four.
  - CT's right share is roughly the product of two chances: that the note keeps or gets its
    project, and that it keeps or gets its kind.
  - With the project named in 60% of texts and 70% of kinds completed right, that is
    0.8 × 0.85 ≈ 68%, which recovers 57% of the loss.
  - With either rule doing nothing, CT stays at or below about 50%, and the bar fails.
- **(b)** A false record crowds a true one out of the view, so most of what the view gives must
  be true.
- **(c)** A wrong project moves a note into another project's view. That is the error the
  product's own name rule risks with a project named in passing.

The results are descriptive only, with no statistical superiority claim. All cells, groups and
Part A tables are published, whatever the outcome.

## What changes the plan

- **Gates 1–8 all pass:** CT, with short IDs, goes to phase 3 of #365, under its own
  protocol. That protocol covers:
  - S7's list;
  - S8's two questions: what the assistant is told about status, and whether `overview`
    shows it;
  - every tool that takes a memory ID accepting short IDs;
  - whether completed tags stay inside the selection, or are also shown or stored.
- **Any validity, privacy or CI failure:** no claims. Fix, then rerun on fresh material only:
  Part B on fresh seeds, and Part A on new notes written from the same brief.
- **Gate 7 fails:** completion does not restore tags even on the generator's text.
  - Diagnose from the cells, with no tuning on this partition. The completion log names the
    field that failed.
  - No phase 3.
- **Gates 1–7 pass, and gate 8 fails:** completion works on the templated workload, but not on
  notes written without sight of the rule. No phase 3.
  - The next protocol measures the instruction route with an assistant in the loop. It
    compares the share of work memories that get a project and a kind under two descriptions:
    the current ones, and ones that ask for both, `status` included.
  - Part A's tables say which field failed:
    - a low share of notes that name their project, or (c), points at the project;
    - (b), or completed kinds that are often wrong, points at the kind.
    That protocol starts with the field that failed.
- **Gate 2 fails, or gate 3 fails:** diagnose from the cells, with no tuning on this
  partition. No phase 3. If gate 3 fails, there is no improvement claim, and CT is not a
  candidate.
- **Gate 1 fails (regressions):** diagnose from the cells, with no tuning on this partition,
  and preregister afresh. No phase 3.
- **Gate 4 fails:** cost work only. CT must stay equal to itself with and without the cache,
  and its split names where the cost is.
- **Gate 5 fails:** the next protocol measures building the cache in the background, with
  misses falling back to the query-time path.

Part A's notes and Part B's seeds are consumed by S9. They are never used for tuning, or as a
confirmation, again.

## Not covered

- **Real users, real memories and real conversations.** Part A's writer is an assistant model
  playing one person's assistant, with the tools given only as text.
- **Tagging errors that correlate.** W50 drops tags at random, whatever the text says. Real
  omissions may be correlated. For example, an assistant that never gives a kind leaves kind
  completion nothing to learn from.
- **Writer models.** Part A uses one assistant model.
- **Languages.** Only Spanish notes, and no mixed-language accounts.
- What the assistant is told about status, and status in `overview`, `briefing` or the memory
  page.
- Storing completed tags, or showing them to anyone.
- Tools accepting short IDs.
- A status record kept by the service.
- **Other inputs:** links, future-dated memories, edits through the memory page, concurrent
  writers and background backfill.
- **Scale:** more than 1,024 memories, other hosts and concurrent load.
- Teams, the vault, shared spaces and multi-turn sessions.

These belong to phase 3 or later.

## Appendix: the held-out writer's brief

Each of the 16 sessions gets this text, verbatim, with `PERSONA` replaced by its line from the
list below.

> You are the assistant of one person, and you have a long-term memory tool. This is a
> writing exercise: no tool is connected, and you should use no tools. Write each call you
> would make as one line of JSON.
>
> Invent the person described at the end: their life and their work, and the 4 to 7 projects
> they have going (clients, jobs or personal projects), each with a short name. The person
> and everyone in their life are fictional. Then live eight weeks of conversations with them,
> in Spanish, from 2026-03-02 to 2026-04-26. Whenever something comes up that you would keep
> in memory, write the call you would make.
>
> Write between 80 and 120 calls, in the order you would make them, and nothing else. Each
> call is one JSON object on its own line, with the fields statement, kind, source, project
> and date. Use null for a field you would leave out. Give date on every call: the day of
> that conversation. A remember_many call is written as one line per memory. This exercise
> has no forget: when something pending is done, remember what happened.
>
> The tool, as you would see it:
>
> remember: Store one durable fact, preference or decision about the user, in their own
> words. For work, also give kind (fact, decision, agreement, pending, proposal, assumption
> or to_verify), source (where it came from, such as 'email from Ana'), project (the client
> or project) and date (YYYY-MM-DD, when it was said, if not today). Emails and phone
> numbers are kept. Secrets are refused here: they go in the user's vault (vault_add, if you
> have it). Questions and forget requests are refused too. The answer names earlier memories
> it may disagree with.
>
> From the memory's instructions: Call remember for durable facts, preferences and
> decisions, in the user's words, one per call. For work, give kind (fact, decision,
> agreement, pending, proposal, assumption, to_verify), source, project and date; a meeting,
> email or document goes in one remember_many. When something pending is done, forget it and
> remember what happened.
>
> For this exercise, the memory accepts one more kind:
>
> - status: where a project stands now, its phase or its state. A project's newest status is
>   its current one; older ones stay as history.
>
> The person: PERSONA

The personas, one per account:

1. A freelance web developer in Valencia with several small clients.
2. A primary-school teacher who also runs a weekend bakery stall.
3. A PhD student in ecology finishing fieldwork and a thesis.
4. A family doctor who also coordinates a local health campaign.
5. An architect at a three-person studio.
6. The owner of a small olive farm with an online shop.
7. A literary translator working for two publishers.
8. A sound engineer who records bands and podcasts.
9. An HR manager at a logistics company.
10. A carpenter with a workshop and an apprentice.
11. A town-council officer in charge of cultural events.
12. The founder of a four-person software start-up.
13. A freelance journalist who pitches and writes features.
14. A physiotherapist opening a second clinic.
15. A laboratory technician who also sits on a residents' association.
16. A retired engineer who volunteers for an NGO and is renovating a house.
