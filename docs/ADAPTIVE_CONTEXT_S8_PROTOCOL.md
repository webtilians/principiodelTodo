# S8 — a status kind for the adaptive context: project status on the real write path

Frozen 2026-12-19. Parent 138981c (master with S7 merged, #389). Written before any S8
code or data.

[S7](ADAPTIVE_CONTEXT_S7_RESULTS.md) failed its continuity gate, so there was no phase 3.
Its rule for that outcome reads: "The next protocol is a product mechanism for project
status, measured on its own before any phase 3." S8 measures one such mechanism:

- the product gains a `status` kind, which the writing assistant gives;
- the selection reads each project's newest status.

The same run also measures the second cause S7 found: the cost of the product's memory
IDs. AGENTS.md prefers one larger experiment to a follow-up. The status mechanism is
gated on its own, and the ID form has its own rule.

As in S7, everything is behind `INFINITO_ADAPTIVE_CONTEXT`, which is off by default.
No user sees any new output, and no tool returns the selection's packet.

## Question and baselines

S7's candidate C is S5's hybrid on what the product stores. It solved 191, 48, 7 and 6
of 360 tasks, and 16, 3, 2 and 1 of the 120 continuity tasks. That gave C − M of +15,
+3, +2 and +1, against a bar of +12. Two failures explain the continuity result:

- **Ambiguous tasks.** C solved 1 of 240.
  - An ambiguous task needs the project's status note and its rival's latest action.
  - C's unresolved view is `overview`'s: each project's newest memory and its open
    items.
  - The status note was among C's status records in 1 of 240 packets.
- **Resume tasks.** About two in three resume queries name no project. For those, C
  took the project of the newest tagged memory, and that was the wrong project in 39,
  35, 20 and 29 of 60 resume tasks.
  - Admin, related and cross-reference notes can be dated up to the cutoff, later than
    any status note or action. So they decide which project looks newest.
  - On the 300 resolved snapshots per condition, every wrong project came from a resume
    task.

A third cause cuts across every stratum: capacity. The product's memory IDs are UUIDs.
On 2,000 public random IDs, the ID value in a packet entry costs these many GPT-2
tokens:

| ID form | Tokens per ID value |
|---|---:|
| A full UUID | 25.5 |
| The first 8 characters of a UUID | 6.05 |
| The generator's 12-character ID | 8.51 |

In S7, C's median packet held 35–37 memories, and P's held 50–54.

**The questions:**

1. With a `status` kind and a selection that reads it, how much continuity does C gain
   over S7's C on the same accounts?
2. Does it then pass S7's gate against the real route and RAG?
3. Does that hold when the writer tags only half the time (W50)?
4. How much more does C solve with short IDs?

**Baselines** at 2,000 GPT-2 input tokens, headers included:

- **C7**: S7's C, with its code unchanged. It is the control for the mechanism.
- **M**, **M1**, **R** and **A**: as in S7, on the same account.
- **On the evaluator's labels:** P and H, with S derived as in S5. They are references
  that use labels the product lacks, and are not gated.

## The mechanism, locked before data

### The `status` kind

**Definition.** Where a project stands now: its phase or its state. A project's newest
status is its current one. Older ones stay as history.

**With the flag on**, the kind check in `AgentMemory._remember_for_work` also accepts
`status`. That is the one check that `remember` and `remember_many` reach, on the local
and the remote server. The kind is stored as `metadata["kind"] = "status"`, and
nothing else in the write changes.

**With the flag off**, `status` is refused exactly as any kind outside `KINDS` is on
master. `KINDS` itself does not change.

**Not changed in S8:**

- the tool descriptions and the instructions;
- `overview`, `briefing` and the memory page;
- device notes, whose kind check stays `KINDS`.

With the flag on, these treat a status memory as they treat any memory whose kind is
not in `KINDS`. For example, `overview` counts it among a project's memories but under
no kind. What the assistant is told about status,
and whether `overview` shows it, are phase 3's questions.

### CS: C with the status view

CS is C7 with two rules changed. The resolved path, cosine, the cache, the packer, the
filters and the rendering are C7's.

**1. Unresolved: the status view replaces `overview`'s view.**

- The projects are the distinct non-empty `project` tags, as in C7. Untagged memories
  give no status record.
- Each project gives its newest memory of kind `status`, if it has one. Then it gives
  its newest open items, kind `pending` or `to_verify`, newest first, up to
  `OVERVIEW_OPEN_ITEMS` (5), without repeats.
- A project with neither a status nor an open item gives nothing.
- The projects go newest first by the newest record they give. Records are ordered as
  in C7: by date, then by write order, then by ID.
- The rest follow by cosine.

**2. Resume with no project named.** The match is the first project of the status view,
in place of the project of the newest tagged memory. If the status view is empty, C7's
rule applies.

On every snapshot whose query names a tagged project, CS's packet equals C7's. Validity
checks this.

### CSI: CS with short IDs

- **The short ID.** Each packet entry's `id` is the shortest prefix of the memory's ID
  that is at least 8 characters long and that no other active memory of the account
  starts with. Filters do not narrow this check.
- **The map.** The selection returns the full IDs and the map from short to full.
  Scoring and provenance go through the map.
- **Everything else is CS's:** the order, the packer (which counts the short entries)
  and the rest of the rendering.
- **No tool accepts a short ID in S8.** If CSI is adopted, tool support goes to phase
  3's protocol.
- **The comparison is not equal.** CSI's IDs are slightly cheaper than the label arms'
  IDs (6.05 against 8.51 tokens). This is reported, not adjusted.

### Code and flag

`select` gains two arguments:

- `view`: `"overview"` or `"status"`.
- `ids`: `"full"` or `"short"`.

The defaults are S7's, so C7 runs S7's code path unchanged. As in S7, C is reachable only
in process, the flag stays off in production, and turning it on for any account is
phase 3's decision.

**Choices made after S7's results.** CS's rules and the short IDs were chosen after
S7's cells showed why C7 failed. The rules come from the product's code and from the
generator's design, and S8's seeds are new. No S8 data informed them.

## Arms, locked before data

**On the real store**, the same opened account in every job:

- **C7**: `select` with S7's defaults.
- **CS**: `select(view="status")`.
- **CSI**: `select(view="status", ids="short")`.
- **M**, **M1**, **R** and **A**: as in S7, including S7's amendment 2 for M1.

**On the evaluator's labels:** P and H, with their code unchanged. S is derived.

**Dropped from S7:**

- **C0.** In S7, C equalled C0 on 1,440 of 1,440 snapshots, and S8 changes no cache
  code. DEV checks C7, CS and CSI with and without the cache, untimed.
- **D.** No gate used it.
- **The label store.** S7 wrote it and never used it (amendment 5). S8 writes only the
  label checkpoint.

## Workload: S5's generator and reader, S7's writer, fresh secret seeds

`observatory/s5_histories.py` and `observatory/s5_reader.py` are unchanged:

- 360 histories: three link-fidelity levels × six strata × 20.
- The same four conditions: 512 raw records at 10, 25 and 50% target density, and
  1,024 at 25%. No total adds 512 at 50% and 1,024 at 25% together.
- The same required IDs, scoring and controls.

**The writer** is S7's, with its amendments:

- refusals are logged;
- the writer level alternates within each override value.

It has one change. Status notes, the template `status` (`Fase de seguimiento` and
`Fase de …`), get kind `status` instead of `fact`. Every other row of S7's kind table is
unchanged.

In the labels, the rival's `current` record is an action, so it is written as
`pending`: in the status view it is the rival project's open item. Under W50, the project and the kind are each
dropped with probability 0.5. The draws come from `"S8-writer:"` plus the history's
secret seed.

**Seeds.**

- The seeds are new.
- The seeds of S1–S7, DEV and main, and of the earlier Codex work folder are checked and
  never reused.

## DEV and execution

DEV uses 18 histories, one per level and stratum, with the writer alternating, and
their own fresh seeds. DEV is used only for:

- Crashes, budget, leaks and provenance.
- Every intended write accepted, `status` included, as a new memory or as an
  exact-duplicate merge. Filter refusals are logged as in S7.
- Every forget deleting exactly its memory.
- Active memories equal to the visible raw records, beyond logged merges and refusals.
- CS equal to C7 on every snapshot whose query names a tagged project.
- C7, CS and CSI each equal with and without the cache.
- Every short ID unique in its account, and mapped to its memory.
- M and M1 loading and fitting.

No success rate is computed on DEV. Nothing changes once measurement data exists.

**Run.**

- One local process, with OMP and OpenBLAS threads at 1, and the flag on.
- Models and the ranker are warmed once on the public history "public-warmup-S8".
- 360 × 4 conditions = 1,440 jobs in random order, seed 8191219, which also shuffles
  the arm order per job.
- **Each job writes three things before the arms:**
  - the label checkpoint;
  - the real account, through the writer;
  - the second account.
- **Timed, per job, as in S7:** every `remember`, in total and its cache part; every
  `forget`; sealing; opening; and the backfill.
- **Timed per attempt:**
  - C7, CS and CSI: from the open store to the read answer, each with its split.
  - M and M1: from `recall` to the fitted text and the read answer.
  - R, A and the label arms: as in S7.
- 10 arms (C7, CS, CSI, M, M1, R, A, P and H), with S derived: 14,400 attempts under
  the exclusive measurement lock. The estimate is 5–6 hours.

**Archive and manifest** are as in S7: a `git archive` of the locked revision with
`core.autocrlf=false`, and a manifest pushed before the lock. The manifest pins:

- inputs, code, models, ranker and tokenizer;
- the order seed and the revision;
- the sealing dependencies read from `S7_SITE`.

Errors and missing results count as failures. No retries.

**Code.** New code goes in:

- `src/infinito3/adaptive_context.py`: the status view, the resume rule and short IDs,
  behind `view` and `ids`.
- `src/infinito3/mcp_server.py`: the `status` kind, accepted only with the flag on.
- `observatory/s8_trial.py` and `observatory/s8_audit.py`. They reuse S5–S7 code
  without changing it, and the writer's one change lives in `s8_trial.py`.
- `tests/test_adaptive_context_s8_v3.py`.

Tests that need numpy, local models or the server SDK skip without them. No S1–S7
module changes, no Teams file changes, and `SensitiveInformationFilter` is untouched.

## Functional checks

These are tests that must pass, plus the DEV run:

1. **Flag off.**
   - Kind `status` is refused with master's message.
   - `KINDS`, the descriptions, the instructions and `overview` are unchanged.
   - The store's schema is master's.
   - S7's functional checks pass unchanged.
2. **Flag on.**
   - `remember` and `remember_many` store kind `status`.
   - Apart from the kind, the stored content and metadata are those of the same call
     with `fact`.
   - Device notes still refuse `status`.
3. **The status view.**
   - It gives each project's newest status, and no older status.
   - It gives open items up to 5.
   - A project with neither a status nor an open item gives nothing, and untagged
     memories give nothing.
   - The projects are ordered by their newest record in the view.
4. **The resume rule.** It picks the first project of the status view, and C7's rule
   when the view is empty.
5. **Equality.** CS equals C7 whenever the query names a tagged project, on randomized
   accounts.
6. **Short IDs.**
   - Each is at least 8 characters, unique in the account, and extended past a shared
     prefix.
   - The map back to full IDs is one to one.
   - Every short ID in the packet maps to an active memory whose content is the entry's
     text.
7. **Filters.** `project`, `kind`, `limit` and `max_chars` each hold for CS and CSI.
8. **Standard library.** `adaptive_context` imports without numpy.

## Scoring and report

Scoring follows S5's rules, with S7's mapping through the writer's log. For CSI, the
mapping also goes through the short-ID map. A breach is as in S7, and the provenance
check covers C7, CS, CSI, M, M1, R and A.

Report per writer level, fidelity level, condition and arm:

- Success over all tasks, the non-structural tasks and the continuity tasks, and by
  stratum.
- Full evidence, literal answer, tokens, peak and ID precision.
- p50 and p95, and the split for each C.
- Paired wins and losses against every arm.

Also report:

- CS − C7 by stratum and writer level.
- On resume tasks, how often the resolved project is the task's own, for C7 and CS.
- On ambiguous tasks, whether the required status record and the rival's record are in
  the packet.
- The status view's size, and how many of its records the packet shows.
- Memories per packet and ID tokens, for CS against CSI.
- CSI − CS.
- C − S and C − H for C7, CS and CSI.
- Write costs and the image, as in S7.

## Gate

**Validity.** Across all 14,400 attempts and 1,440 jobs, zero of each:

- Errors, missing or malformed results, or token mismatches.
- Breaches in any arm.
- Jobs where the active memories differ from the visible raw records, beyond logged
  merges and refusals.
- Jobs where a write or forget did something other than intended.
- Snapshots whose query names a tagged project where CS differs from C7 in text, IDs
  or tokens.
- CSI short IDs that are not unique in the account, or that map to no active memory.

The write log must also be complete.

**On CS, against the real route.** With fidelity and writer levels pooled, 360 tasks per
condition:

1. **No regression.** At every condition, zero tasks solved by M or by M1 and failed
   by CS.
2. **Continuity.** At every condition, on the 120 continuity tasks:
   - CS − M ≥ +12 net, and CS − M1 ≥ +12 net;
   - at each writer level, on its 60 continuity tasks, CS − M ≥ +6 and CS − M1 ≥ +6.

**Against RAG at equal budget:**

3. At every condition and writer level, CS − R ≥ 0 net. Pooled over the three 512
   conditions and both writer levels, CS − R ≥ +36 net.

**Cost:**

4. CS p95 ≤ 150 ms at each of the four conditions.
5. The cache part of a write, p95 ≤ 10 ms per memory at each condition.

**Privacy and CI:**

6. All of these:
   - zero breaches;
   - every functional check passing;
   - `SensitiveInformationFilter` unchanged;
   - `python -m pytest tests/test_*v3.py` and every CI job green.

**The mechanism on its own:**

7. At every condition, CS − C7 ≥ +12 net on the 120 continuity tasks.

Gates 1–6 are S7's, applied to CS unchanged.

**The ID form.** This rule is separate and does not decide CS. CSI is adopted for phase
3 if all three hold:

- CSI passes validity;
- CSI − CS ≥ 0 net at every condition and writer level;
- CSI − CS ≥ +36 net pooled over the three 512 conditions and both writer levels.

The results are descriptive only, with no statistical superiority claim. All cells and
groups are published regardless of the outcome.

## What changes the plan

- **Gates 1–7 all pass:** CS goes to phase 3 of #365, under its own protocol. That
  protocol covers S7's list:
  - opt-in per account, off by default;
  - first, 50 queries in shadow next to the usual answer, without changing it;
  - no contents or IDs in telemetry;
  - the character budget the hook will use;
  - a backfill first, because C0's p95 with 1,024 memories was 1,315 ms in S7.

  It also covers two new questions:
  - what the assistant is told about status;
  - whether `overview` shows it.

  If the ID rule holds, phase 3 also uses short IDs, with every tool that takes a
  memory ID accepting them.
- **Any validity, privacy or CI failure:** no claims. Fix, then rerun on fresh seeds
  only.
- **Gate 7 fails:** the `status` kind, as the writer gives it, does not carry status
  into the selection.
  - Diagnose from the cells, with no tuning on this partition. No phase 3.
  - The next candidate is a status record kept by the service, S7's other example,
    under its own preregistration.
- **Gate 7 passes, and gate 2 fails only at W50:** status depends on tagging.
  - The next protocol makes tags reliable first, through the writer's instructions or
    a project and kind inferred from the text.
  - It is preregistered. No phase 3.
- **Gate 2 fails otherwise:** diagnose from the cells, with no tuning on this
  partition. No phase 3.
- **Gate 1 fails (regressions):** diagnose from the cells, with no tuning on this
  partition, and preregister afresh. No phase 3.
- **Gate 3 fails:** no improvement claim, and CS is not a candidate.
- **Gate 4 fails:** cost work only. CS must stay equal to itself with and without the
  cache, and CS's split names where the cost is.
- **Gate 5 fails:** the next protocol measures building the cache in the background,
  with misses falling back to the query-time path.
- **The ID rule fails:** phase 3 keeps full IDs, and the ID cost is reported. If CS
  fails but the ID rule holds, short IDs carry over to the next candidate.

## Not covered

- Real users, real memories and real assistants. The writer is a policy, and W50 models
  only random loss of tags.
- What the assistant is told about status, and status in `overview`, `briefing` or the
  memory page.
- A status record kept by the service.
- Links. Nothing in the product writes work notes.
- What the hook will count tokens with in production, and Claude's own tokenizer.
- Tools accepting short IDs.
- Future-dated memories, edits through the memory page, concurrent writers and
  background backfill.
- More than 1,024 memories, other hosts and concurrent load.
- Teams, the vault, shared spaces and multi-turn sessions.

These belong to phase 3 or later.
