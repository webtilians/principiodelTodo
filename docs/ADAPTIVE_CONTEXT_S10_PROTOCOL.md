# S10 — phase 3 of #365: C8 in shadow beside the hook, and the instruction route, on one opted-in account

Frozen 2026-12-20. Parent 1b6a3b9 (master, with S9 merged as #405). Written before any S10 code or data.

S10 is the first trial of the adaptive context on real use. It is personal and reversible:

- one account, the maintainer's, opted in by name;
- nothing the hook delivers changes;
- in a second period, that account's assistants are asked for a project and a kind on every
  memory about work, `status` included.

Its purpose is to decide whether C8's packet should replace what the hook delivers, for that
account, in a later step under its own protocol. S10 itself shows no one a new packet.

## Why C8, and why now

S9's rule for its outcome reads "No phase 3". That rule was about CT, C8 with completed tags:
completion did not restore tags reliably. S10 does not claim otherwise. It carries no
completion, and nothing here reinterprets S9's gates.

The maintainer decided on 2026-12-20, after S9's results, to take C8 to phase 3 for these
reasons:

- **C8 lost no task to the real route on the workload.**
  - In S9, C8 lost 0 tasks to M, M1 and R, at every condition and writer level.
  - It beat M by +77, +69, +41 and +40 on the 120 continuity tasks.
  - Its p95 was 45, 41, 41 and 69 ms.
  - In S8, CS, which is C8 with full IDs, lost none either.
- **Its gain lives where memories carry a project and a kind.**
  - Under W100, C8 beat M by +60, +58, +36 and +36 on 60 continuity tasks.
  - Under W50, it beat M by +17, +11, +5 and +4.
  - S9's notes showed that inferring tags from text fails on the kind.
- **What the lab cannot say** is how often real assistants give a project and a kind, and
  whether C8 helps on real questions. Only real use can answer that, and a shadow can do so
  without changing any answer.

S9 also pointed to the instruction route as its next protocol: asking the assistant for both
fields, `status` included. S10 measures it in the same trial, as its second period. AGENTS.md
prefers one larger experiment over many small follow-ups.

## Questions

1. **Help.** On the maintainer's real messages, does C8's packet give the assistant what the
   message needs more often than what the hook delivers today (M), and than store-all semantic
   RAG (R) at the same budget, without more misleading items?
2. **Tags.** How often do assistants give a project and a kind today? Does asking for both,
   `status` included, raise that share?
3. **Status.** When assistants write status records, does C8 do better on messages that name
   no project? This is descriptive.
4. **Cost.** What does the shadow add to the hook's recall? What does the cache add to each
   write, and what does the backfill take?

## Arms, locked before data

All three arms read the same opened account, in the same request, from the same hook message.

- **M, the hook as it is.** These are the memories in the answers that the hook's calls get
  from `recall`:
  - the message call, `recall(query, limit=20)`, which gives the top 20 by the meaning ranker,
    plus the memories that its associations join (`_joined`);
  - on a session's first message, also the pending call, `recall("pending work", limit=15,
    kind="pending")`.

  M's memories are read from the answer's lines, `[id] (…) "…"`. The guidelines are the same
  for every arm, and the agent's views are not memories, so neither is compared.
- **C8, S8's CSI with its code unchanged.**
  - The call is `select(store, ranker, query, count=len, budget=room,
    prefix=CONTEXT_HEADER + "\n", view="status", ids="short")`, with tags given.
  - `room` is `HOOK_CHARS` minus the hook's guidelines block and its separator, when the
    account has guidelines. That is the characters M's part had in the hook's output.
  - The query is the message call's query, as the server received it (at most 600
    characters).
  - The count is in characters, because the product has no tokenizer and the hook fits by
    characters. `len` is additive, so the packer's segment check holds, and `PRETOKEN`'s count
    is a lower bound on it.
  - C8 has one call. On a first message, its one packet stands against M's two parts.
- **R, store-all semantic RAG at the same budget.**
  - It takes the account's active memories in order of the ranker's cosine to the query, with
    ties broken by ID.
  - It packs them with C8's packer at the same `room`, count and prefix, and renders them as
    C8 does, with short IDs.
  - R is AGENTS.md's baseline. M is the product's own semantic route, but it stops at 20
    memories, so it is not R.

**No status records exist in period 1,** because `status` is refused there, as it is today. So
there, C8's view for a message that names no project gives each project's open items only. In
period 2 it can also give each project's newest status.

## Population and periods

**One account**, named in `INFINITO_ADAPTIVE_SHADOW_ACCOUNTS`. Only signed-in personal account
memories are covered. These never are:

- Teams spaces;
- private addresses;
- workers and device routes;
- the local memory of `infinito-mcp`.

**Hook calls only.** A `recall` call is the hook's when both of these hold:

- its app is a client registered by `infinito-remote login`, whose name starts with
  `INFINITO on `;
- its arguments are the hook's:
  - for the message call, a query, limit 20, and no project, kind or max_chars;
  - for the pending call, query "pending work", kind "pending" and limit 15.

A pending call is joined to the latest message call from the same OAuth client within 10 s
before it. The agents' own recall calls are not shadowed.

**Period 1, today's instructions.**

- It lasts at least 14 days and covers at least 150 shadowed message calls, whichever comes
  later. It ends at 28 days in any case.
- Tool descriptions, instructions and accepted kinds are master's.

**Period 2, the instruction route.**

- It starts when period 1's review is scored, and it has the same length rules.
- For the opted-in account only, three texts change, given verbatim under Period 2's texts.
- `remember` accepts kind `status`.
- Nothing else changes. `recall`, `overview`, the briefings and the list tools show what they
  show today, and `overview` does not treat `status` apart.
- The Stop hook's checkpoint text is client-side, and it is unchanged in both periods. It
  already asks for kind `pending` and the project.
- A session that started before the switch may keep its old descriptions. That is reported,
  not corrected.

**End.**

- The review file is deleted.
- The meaning cache is dropped from the account's image, unless the next protocol keeps it.
- Period 2's texts go back to master's.

Every step needs the maintainer's yes: the deploy, the opt-in, the switch to period 2 and the
end.

## The shadow, locked before data

**Where.** In `remote.py`'s `recall` tool, inside the same `SealedMemories.use` call as the
answer, for the opted-in account only:

1. The answer is built first, exactly as today.
2. M's memories are read from it.
3. C8 and R are computed on the same open store, with the cache.

The answer returned is byte-identical to master's, and the hook receives nothing new.

**The cache.**

- At opt-in, `adaptive_context.backfill` writes every active memory's vector into the
  account's image, as an operator's step. Its time and the account's memory count are
  recorded.
- From then on, `adaptive_context.attach` keeps each new memory's vector at write, for that
  account only.
- The server keeps `INFINITO_ADAPTIVE_CONTEXT` off. It would attach the cache and accept
  `status` for every account.

**Recorded per message call.** These are aggregates, with no words, IDs, queries or project
names:

- How C8 resolved the message: by name, by resume or neither.
- Whether it was a first message, with a pending call joined.
- Each arm's memory count and characters.
- The overlaps C8∩M, C8∩R and M∩R, and whether all three sets are equal.
- Time for C8, for R and for the whole shadow, and the time of the answer itself.
- Cache hits and misses.
- Errors, by exception type name only.
- Queries the secret filter refused, as a count.

**The review sample.**

- Each period keeps a reservoir of 60 message calls, drawn among those whose three memory sets
  are not all equal. The reservoir uses Algorithm R, with a fresh secret seed per period that is
  kept in the sealed file.
- An entry holds:
  - the time;
  - the query, at most 600 characters;
  - each arm's memory IDs, with the pending call's IDs added when one is joined;
  - the C8 resolution.
- It holds no copy of any memory's words. They are read from the store at review time.

**Where it is kept.**

- The sample and the aggregates go in `adaptive_trial.sealed`, in the account's folder. It is
  sealed with the account's key, as `guidelines.sealed` is.
- It is not added to `remote_backup.PERSON_FILES`, so no backup copies it.
- It is readable only in a signed-in request of that account.

**Safety rules.**

- **Secrets.** `SensitiveInformationFilter().inspect` checks every query before it is kept. A
  query it refuses is never kept, and the call is only counted. The filter is not changed.
- **Forget.** When the store deletes memories, every entry that lists any of them, in any arm,
  is dropped in the same request, before the answer. Aggregates hold no IDs, so they stay.
- **Expiry.** An entry older than 30 days is dropped at the next write.
- **Removal.** Removing the account deletes the file. Switching the shadow off stops new
  entries.
- **Failures.** A failure inside the shadow is counted and never raised. The answer stands as
  built.

## Period 2's texts, verbatim

These apply only to the opted-in account in period 2. They are delivered through middleware on
`initialize` and `tools/list`, as `_WorkerToolsFor` does for the worker tools. The memory page
shows the instructions that the account's apps receive.

**`remember`'s description:**

> Store one durable fact, preference or decision about the user, in their own words. For work,
> always give kind (fact, decision, agreement, pending, proposal, assumption, to_verify or
> status) and project (the client or project), and also source (where it came from, such as
> 'email from Ana') and date (YYYY-MM-DD, when it was said, if not today). status is where a
> project stands now, its phase or its state: when that changes, remember the new status; the
> newest is the current one, and older ones stay as history. Emails and phone numbers are kept.
> Secrets are refused here: they go in the user's vault (vault_add, if you have it). Questions
> and forget requests are refused too. The answer names earlier memories it may disagree with.

**`remember_many`'s description:**

> Store several memories in one call, such as everything a meeting, an email or a document
> established: its facts, decisions, agreements, pending items and where each project now
> stands. Each statement must make sense alone. For work, always give kind and project, once
> for all of them or per item, and also source and date.

**The line of the server's instructions on `remember`:**

> - Call remember for durable facts, preferences and decisions, in the user's words, one per
>   call. For work, always give kind (fact, decision, agreement, pending, proposal, assumption,
>   to_verify, status) and project, and also source and date; a meeting, email or document goes
>   in one remember_many. When a project's phase or state changes, remember its new status
>   (kind status). When something pending is done, forget it and remember what happened.

Master's texts are in `mcp_server.TOOL_DESCRIPTIONS` and `mcp_server.INSTRUCTIONS`, at
1b6a3b9.

## Measurements

### A. Tags, per period

**Included memories** are new memories that an app wrote through `remember`, `remember_many`
or the keep statements of `forget`, between the period's first and last day. These are
excluded:

- memories written on the memory page, by "the user";
- refusals and duplicate merges;
- memories with `photo`, `origin`, `event`, `device_observation` or `people_schema` metadata;
- memories forgotten before the count, which are gone and are reported as a count.

**Reported:**

- the share of included memories with a project, with a kind, and with both;
- the counts by kind, `status` included;
- **active project-weeks**: ISO weeks in which a project tag has at least 3 included
  memories. Reported is the share of them that have at least one `status` memory.

All of these are counts and shares. No project name is reported.

### B. The shadow's aggregates, per period

Reported:

- message calls, those shadowed, and those by C8's resolution;
- first messages;
- the share of calls whose three sets are equal;
- the overlaps, and each arm's size;
- p50 and p95 of the shadow's time and of the answer's own time;
- the cache's part of each write, as p50 and p95;
- the backfill's time and the account's memory count;
- errors, queries refused by the filter, and entries dropped by forget or expiry.

### C. The blind review, per period

**Who and where.**

- The maintainer reviews alone, on his own data.
- The review is a view of his memory page, behind the shadow's flag and visible only to the
  opted-in account.
- It runs after the period ends, over every entry still in the reservoir.

**For each entry:**

1. **The question, alone first.** "¿Este mensaje necesita algo de la memoria para responderse
   bien?" The answer is yes or no. A no skips the entry, and it is counted.
2. **The packets.** Each distinct memory set among the three arms is shown once, in random order
   with a recorded seed, under a neutral letter.
   - Each memory is one line, `date · kind · project — text`. Missing fields are left out, IDs
     are left out, and the lines run oldest first.
   - Arms with equal sets share one packet. Nothing shows which arm shares which.
3. **For each packet**, two ratings:
   - "¿Tiene lo que el asistente necesita para responder a este mensaje?" sí (2), en parte (1)
     or no (0);
   - "¿Contiene algo que llevaría a un error?" This means an old state shown as current,
     something from another project, or something done shown as pending. The answer is sí or no.

**When ratings are final.** The key is shown only after every entry of the period is rated.
Ratings are final from then on.

**The score.** A shared packet's rating counts for every arm that shares it. For each pair of
arms, a message is a win for the arm with the higher score, a loss for the other, and a tie
when the scores are equal.

## Gates

### Safety

Every safety gate must hold. One failure switches the trial off: the variables are removed and
the server restarts. Nothing measured with that failure is reported.

- **G0, off means off.** With `INFINITO_ADAPTIVE_SHADOW` unset:
  - the module is not imported;
  - no table, file or middleware is created;
  - every tool output equals master's.
- **G1, no visible effect in period 1.** With the shadow on:
  - every tool answer is byte-identical;
  - the account's memory rows are byte-identical;
  - the only additions are the `meaning_cache` table in the image and `adaptive_trial.sealed`.
- **G1b, period 2 changes only its list.** It changes only the three texts and the accepted
  `status`, and only for the opted-in account.
- **G2, no leaks.** No query, memory word, ID or project name goes to logs, exceptions or
  aggregates, or anywhere outside the sealed file. There is no network call, and there are no
  disk writes outside the account's folder.
- **G3, forget.** Entries that list a deleted memory are gone before `forget` answers.
  Removing the account deletes the file.
- **G4, cost.**
  - The shadow's p95 is at most 150 ms per message call, over each period, on the server.
  - The cache's part of a write has a p95 of at most 10 ms.
- **G5, CI.**
  - `python -m pytest tests/test_*v3.py` and every CI job are green.
  - `tests/test_remote_teams*_v3.py` and `tests/test_remote_keys_v3.py` are unchanged and
    green.
  - `SensitiveInformationFilter` is unchanged.

### Evidence for the visible step

This evidence never switches anything on by itself.

Let N be the reviewed entries that need memory, pooled over both periods. Each period needs at
least 25 of them. Otherwise that period is insufficient evidence.

- **V1, help against the hook.** Pooled, C8's wins minus losses against M are at least
  0.2 × N. In each period, the difference is at least 0.
- **V2, against RAG at equal budget.** In each period, C8's wins minus losses against R are at
  least 0. Pooled, they are at least 0.1 × N.
- **V3, no regression.** M rated sí and C8 rated no on at most 0.05 × N entries, pooled.
- **V4, no more harm.**
  - Pooled, C8's packets flagged as misleading are no more than M's.
  - They are at most 0.05 × N.

### Evidence for the instruction route

Each period needs at least 100 included memories. Otherwise that period is insufficient
evidence.

- **T1.** The share with both a project and a kind rises by at least 15 points from period 1
  to period 2, or it reaches at least 90% in period 2.
- **T2.** In period 2, at least half of the active project-weeks have a `status` memory.

**Why these bars.**

- **V1** asks C8 to win one review in five more than it loses. That gain is worth a visible
  change on the person's own memory.
- **V2** is AGENTS.md's comparison at equal budget, applied to real data that was not used to
  tune C8.
- **V3 and V4** keep a visible step from trading one kind of help for a new kind of error.
- **T1**: S9's held-out writer, which was asked for the fields by the exercise's format, gave
  both on about 93% of its notes. A route that brings real assistants to 90% makes tags as
  reliable as the lab assumed under W100.

The results are descriptive only, with no statistical superiority claim. One reviewer on one
account cannot support one. All aggregates and review tallies are published, whatever the
outcome, with no words, IDs, queries or project names.

## What changes the plan

- **Safety gates and V1–V4 pass:** write the visible step's protocol for the opted-in
  account. It covers:
  - the hook delivering C8's packet instead of M's, opt-in and reversible;
  - every tool that takes a memory ID accepting short IDs;
  - the header and the character budget, as fixed here;
  - whether `overview` shows `status`.
- **The same, but V1 holds only in period 2:** the help depends on status records. The visible
  step goes only together with period 2's instructions.
- **T1 and T2 pass:** period 2's texts become a candidate for every personal account, under
  their own protocol. Teams stays out.
- **T1 fails:** instructions alone do not make tags reliable. The next protocol is a
  service-side mechanism. Two examples:
  - `remember` asking for a missing project or kind;
  - a status record kept by the service.

  Nothing that depends on `status` becomes visible.
- **V1 or V2 fails:** no visible step. Diagnose from the aggregates by C8's resolution (name,
  resume, neither), with no tuning on this data. The hook stays as it is.
- **V3 or V4 fails:** no visible step. The cases are described in aggregate only.
- **A period is insufficient evidence:** it is extended once, by up to 14 days. If it is still
  short, it is reported as insufficient and there is no visible step.
- **Any safety gate fails:** switch off, fix, and restart from period 1 with new dates.

## Implementation, locked before data

**New code:**

- `src/infinito3/adaptive_shadow.py`:
  - the opt-in;
  - hook-call matching and the joining of pending calls;
  - the arms M, C8 and R;
  - the reservoir, the sealed file and the aggregates;
  - period 2's texts.

  It uses the standard library only, with numpy only where the ranker already needs it.
- `tests/test_adaptive_shadow_v3.py`.

**Minimal hooks, behind the flag:**

- `remote.py`:
  - the recall tool's shadow;
  - the cache, attached per opted-in account in `SealedMemories.use`;
  - the period 2 middleware;
  - the purge hook;
  - removing the file with the account.
- `mcp_server.py`: `AgentMemory` takes its accepted kinds as an optional argument. Without it,
  nothing changes.
- `remote_memory.py`: the review view.

**Unchanged:**

- `adaptive_context.py`;
- the S1–S9 modules;
- `SensitiveInformationFilter`;
- the Teams files and `remote_keys.py`;
- the hook in `remote_client.py`.

**The variables:**

- `INFINITO_ADAPTIVE_SHADOW=on`;
- `INFINITO_ADAPTIVE_SHADOW_ACCOUNTS=<account>`;
- `INFINITO_ADAPTIVE_SHADOW_PERIOD`, set to 1 or 2.

With the first unset, nothing is imported.

**The deploy** to the server is a separate decision of the maintainer, taken after the code's
pull request is merged.

## Functional checks

These are tests that must pass, plus the DEV run:

1. **Off.** G0, with tool outputs compared to master's on randomized accounts.
2. **No visible effect.** G1: every memory tool's answer and the account's rows are
   byte-identical, with the shadow on and off, in period 1.
3. **Period 2.**
   - The three texts are listed for the opted-in account only.
   - `status` is accepted for that account only, and refused elsewhere.
   - Other accounts and Teams see master's texts.
4. **Matching.**
   - Only the hook's calls are shadowed.
   - A pending call joins the right message call, within 10 s and from the same client.
   - Agents' calls and filtered calls are not shadowed.
5. **Arms.**
   - M's IDs equal the answer's memories, joined ones included.
   - C8 equals `select` with the arguments above.
   - R equals the cosine order packed at the same room.
   - No arm exceeds `room`.
6. **Secrets.** A query that the filter refuses is never in the file, and it is counted.
7. **Forget and expiry.** G3, and entries over 30 days old dropped.
8. **No leaks.** G2: logs, exceptions and aggregates are scanned for the queries, words and IDs
   of a test account.
9. **Review.**
   - Packets are neutral and deduplicated.
   - The key stays hidden until every entry is rated.
   - Ratings are final afterwards.
10. **Standard library.** `adaptive_shadow` imports without numpy.

## DEV

DEV runs a local server with a test account and test memories, never the maintainer's. The
real `infinito-remote context` hook is pointed at it, and DEV checks:

- matching and joining on real hook traffic;
- that the registered app names of the account's clients match the rule only for the hook,
  INFINITO Desktop included;
- the arms, the budget and the answers' identity;
- the sealed file, forget, expiry and the filter;
- period 2's middleware;
- the review view end to end, on test data.

No success rate is computed on DEV. Changes after DEV and before period 1 are amendments,
written into the results with their reason.

## Order

1. Implement, run DEV, and open the code's pull request. The maintainer merges it.
2. The maintainer decides the deploy.
3. Opt in and backfill, recording the memory count and the backfill's time.
4. Run period 1, then review it.
5. Switch to period 2, run it, then review it.
6. Write the report. Delete the review file, drop the cache unless it is kept, and restore the
   texts.

## Limits, stated before data

- **One account,** whose owner is also the reviewer. The owner wrote the arms, so the
  blinding hides each packet's arm, but not the trial's purpose.
- **The periods follow each other,** so the work and the projects change between them.
  Period 2's effect on tags is confounded with time.
- **Clients cache tool descriptions** per session.
- **The results do not generalize** to other people or other assistants.

## Out of scope

These belong to later protocols:

- the visible step;
- other accounts, Teams, shared spaces and the vault;
- completion (S9's CT);
- changing the hook or `overview`;
- the cognitive engine and its associations, beyond what `recall` already joins.
