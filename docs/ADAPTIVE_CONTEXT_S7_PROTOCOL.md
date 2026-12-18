# S7 — phase 2 of #365: the hybrid on the real write path, without evaluator labels

Frozen 2026-12-18. Parent 55d810d (master with S6 merged, #386). Written before any
S7 code or data.

S7 integrates the candidate into `src/infinito3/`, isolated and behind a flag that is
off by default. It shows no user any new output. The measurement is research in the
observatory. One run answers phase 2 of milestone #365:

- Does selection work on what the real write path stores, without the evaluator's
  layers, work notes or links?
- Does it lose any task the real MCP route solves?
- Does it beat that route on continuity, and RAG at equal budget?
- Is it within the cost bar?

## Question and baselines

S5 and S6 measured H on records labelled by the generator:

- a project topic on every record;
- a `current` status layer;
- work checkpoints whose links point to the answer.

On those labels, H solved 360 / 336 / 189 / 189 of 360 in S6. With its write-time
cache (W), its p95 was 31.59 ms with 1,024 memories. #365 asks phase 2 to check that
selection works without labels or work notes provided by the evaluator. Three of H's
inputs have no source in the product today, and two have a production substitute:

| H's input in S5/S6 | What the product has | S7 |
|---|---|---|
| Topic on every record | `project`, given by the writing assistant or left empty | Read from the memory |
| `current` status layer | No status. `overview` lists each project by last activity, with its open items (`pending`, `to_verify`) | Status records are what `overview` shows |
| Work checkpoints and links | Nothing writes them. MAM-S1.7B was rejected on 17/12 | No links |
| potion-multilingual-128M through model2vec, float32 | `semantic.MeaningRanker`: the same model, int8, with its own segmentation, about 0.9 ms per text on this host | The production ranker |
| GPT-2 counts | No tokenizer. The hook fits by characters | Injected counter, GPT-2 in the run (below) |

Baselines, all at 2,000 GPT-2 input tokens, headers included:

- **M**: the real MCP route, as the hook reaches it on any message.
- **M1**: the same route on the first message of a session, where the hook also adds
  the pending recall.
- **R**: store-all semantic RAG, unchanged. This is the AGENTS.md baseline.
- **A**: `CognitiveEngine.recall`, measured apart from M, as #365 asks.
- **On the evaluator's labels:** D, P, H and derived S, as in S5. They are
  references that use labels the product lacks, and are not gated.

## The candidate C, locked before data

C is S5's H with each evaluator input replaced by what the product has. It lives in a
new core module, `src/infinito3/adaptive_context.py`:

- It is standard-library only, with numpy optional, as `semantic.py` is.
- It reads only the account's active memories, through the store that
  `SealedMemories.use` opens for that account.

**Memories.** Each active memory provides:

- Its ID and content.
- `said_at`, which is its date. Ties go to the later write, then to the ID.
- `project`, which may be empty.
- `kind`, which may be empty.

Rendering is H's: `{"untrusted_memory_data":[{"id","text"}...]}` in date order,
after S1's prefix.

**Project resolution.** As P's `resolve`, on product fields:

1. **The project names.** They are the distinct non-empty `project` values among the
   active memories.
2. **A match.** A project matches when a word of its name is a query word.
3. **No match, with a resume word.** If no project matches and the query has one of
   S4's `RESUME` words, the match is `overview`'s first project: the one whose
   newest memory is newest. This replaces "the newest `current` record's topic".

A memory belongs to a matched project when `mcp_server._is_about` says so: by its
tag, or, if it has no tag, by the project's name as a whole word in its content.

**Order.**

- **Resolved.** P's fused order: the memories of the matched projects by reciprocal
  rank fusion of cosine and recency, with constant 60, then the rest by cosine. There
  are no links.
- **Unresolved.** First, the status records, then the rest by cosine. The status
  records are `overview`'s view, as records:
  - The projects go most recently active first.
  - Each project gives its newest memory.
  - Each project then gives its newest open items, kind `pending` or `to_verify`, up
    to `OVERVIEW_OPEN_ITEMS` (5), newest first, without repeats.
  - Untagged memories give no status record. They are found by meaning, as
    `overview` says.

**Packer.** S5's fast packer, unchanged. One greedy pass admits each candidate if
the packet still fits, counting each entry incrementally and recounting the final
payload in full. Any difference is an error.

- C takes the counter as an argument, as H takes `count`.
- The run injects GPT-2, the same counter as every arm, for equal budget.
- What the hook in production will count with is phase 3's question.
- No count is cached.

**Cosine.** Scores come from `MeaningRanker.vector`, the normalized float32 mean of
the int8 rows. A single matrix product against the query vector gives them, with
ties broken by ID.

**Write-time cache.** This is S6's cache, keyed by memory, on the real write path.

- **Storage.** A table `meaning_cache(memory_id PRIMARY KEY, model, content_sha256,
  vector)` in the account's own SQLite image, sealed with it.
- **The model fingerprint.** It is the SHA-256 of the ranker's `pieces.txt`,
  `scores.f32` and `model.safetensors`, computed once per process.
- **Writing a row.** With the flag on and a ranker loaded, `store.add` writes the row
  in the same transaction as the memory row. Either both are kept or neither is.
- **Reinforcement** of the same words keeps the row.
- **Purge** (`forget`, and the purge inside `_correct`) deletes the row in the same
  transaction. It does so whenever the table exists, with the flag on or off. A
  forgotten memory's vector never survives it.
- **Using a row.** A row is used only if its model and content hash match. Any other
  memory falls back to computing its vector at query time, which is H's path. Reads
  never write.
- **Backfill.** An explicit operation, run per account by the operator, fills
  missing rows. It is idempotent and timed per memory.

**The flag.** `INFINITO_ADAPTIVE_CONTEXT=on`, off by default.

- **Off.** No cache table is created, and every tool's output and every stored byte
  stays as on master.
- **On.** Only the cache rows are added at write.
- **Either way,** C is reachable only in process. No tool returns its packet in
  S7. Showing it to users, in shadow mode first, is phase 3.

**Filters.** C accepts the recall tool's filters with the same meaning:

- `project`: by `_is_about`.
- `kind`: exact.
- `limit`: the most memories admitted.
- `max_chars`: the most characters in the rendered packet.

The run passes none, as the hook does. Tests check each one.

**No production change from S7 itself.** The flag stays off in production. Turning it
on for any account is phase 3's decision.

## Arms, locked before data

**On the real store**, the same opened account in every job:

- **C**, the candidate, with every active memory cached.
- **C0**, the same code with the cache read switched off. Every vector is computed at
  query time, as for memories that predate the cache.
- **M**: `AgentMemory.recall(query[:600], limit=20)` with the meaning ranker. Its
  vector cache is emptied per call, as in S5. Then:
  - the hook's `CONTEXT_HEADER`;
  - `remote_client.fit` at `HOOK_CHARS`;
  - `{"context": text}` after the common prefix;
  - a refit with 500 fewer characters until the input is at most 2,000 tokens.
- **M1**: M plus the first-message part of the hook. That is
  `recall("pending work", limit=HOOK_PENDING, kind="pending")` under
  `PENDING_HEADER`. The two parts are joined and fitted as `remote_client.context`
  does, then refitted as M.
- **R**: `retrieve(arm="R")` unchanged, on the account's active memories. Each memory
  is a record with its ID, content and date.
- **A**: `CognitiveEngine.recall` k=5 on the account's store, through S1's A adapter.

**On the evaluator's labels**, as in S5 and S6 and with their code unchanged:

- **P**: S5's `project_fast`.
- **D**: `s3a_incremental.fast`.
- **H**: S5's `hybrid`, with links.
- **S**, derived as in S5.

The account has no views or guidelines. The remote wrappers `with_views` and
`with_guidelines` would return M's answer unchanged, so they are not in the timed
path. DEV checks this through the real recall tool.

## Workload: S5's generator and reader, a writer, fresh secret seeds

`observatory/s5_histories.py` and `observatory/s5_reader.py` are unchanged. They
give:

- 360 histories: three link-fidelity levels × six strata × 20.
- The same four conditions: 512 raw records at 10, 25 and 50% target density, and
  1,024 at 25%. **No total adds 512 at 50% and 1,024 at 25% together.**
- The same required IDs, scoring and controls.

The strata cover what #365 lists:

- Natural-language requests and distractors.
- Project changes (switch).
- Ambiguous references.
- Rectification (correction).
- Forgetting (forget).
- Resume.

On labels, the link-fidelity levels only change which work notes exist, and C sees
no work notes.

**The writer.** It replaces the evaluator's labels with what a writing assistant
gives `AgentMemory.remember`. Its policy is fixed here.

- **What is written.** Every record that is visible at the cutoff and has no
  sources, in order of (known, event, ID): `remember(text, kind, project, date)`.
  - The date is 2026-01-01 plus the event day.
  - The source and author are left empty.
  - The stored content equals the text: every work text names its project.
- **The kind** follows the product's own definitions (`kind_about`):

  | Text | Kind |
  |---|---|
  | An action, with any verb in `VERBS` | `pending` |
  | A cancellation, priority or closing note, with S5's cancel and priority verbs | `decision` |
  | A status note (`Fase de …`) | `fact` |
  | Admin, related and cross-reference notes | `fact` |
  | The identity line | Plain `remember(text)`, with no kind and no project |

  Every text falls in exactly one row, by its template. The writer asserts it.

- **Exact duplicates.** The product merges a text that is already stored into that
  memory, as reinforcement. The writer logs the merge and maps both generator IDs to
  the one memory. Crediting it credits both.
- **Forgetting.** Each revoked record is written at its `known` day and forgotten
  with `AgentMemory.forget` on the next day, in the same order, which deletes it for
  good. Its summary
  and work note are evaluator notes and are not written.
- **Another account.** The cross-account record is written to a second account in
  the same job.
- **Not written:**
  - records known after the cutoff;
  - records dated after the cutoff;
  - work notes, summaries, and foreign or cyclic notes.

  The product has no rule for future-dated memories, so that control is not covered.
- **Writer fidelity**, a design factor. Within each level × stratum cell of 20, the
  histories alternate:
  - **W100:** every work memory gets its project and kind.
  - **W50:** each work memory independently loses its project with probability 0.5,
    and its kind with probability 0.5. The draws come from the history's secret
    seed.

**Storage.** Each account's store is sealed once at the end of the job's writes,
then opened again through `SealedMemories.use` for the queries. The run seals once
per job and not once per write. Sealing per request is the service's own cost and
not C's.

**Seeds.**

- The seeds are new.
- The seeds of S1–S6, DEV and main, and of the earlier Codex work folder are checked
  and never reused.
- The S5 wording is kept, as in S6.
- C's rules and the writer were fixed from the product's code and the generator's
  design, before any S7 data. No S5 or S6 cell was used to choose them.

## DEV and execution

DEV: 18 histories, one per level and stratum, with the writer alternating, and their
own fresh seeds. DEV is used only for:

- Crashes, budget, leaks and provenance.
- Every intended write accepted, as a new memory or as an exact-duplicate merge, with
  no supersession or refusal.
- Every forget deleting exactly its memory.
- The account's active memories equal, by ID map and text, to the visible raw
  records.
- Every cached vector equal, in bytes, to `MeaningRanker.vector` of the memory's
  content.
- C equal to C0 on every snapshot.
- M and M1 loading and fitting.
- The real recall tool, on a test server, giving M's answer unchanged for an account
  with no views or guidelines.

No success rate is computed on DEV. Nothing changes once measurement data exists.

**Run.**

- One local process, with OMP and OpenBLAS threads at 1, and the flag on.
- Models and the ranker are warmed once on the public history "public-warmup-S7".
- 360 × 4 conditions = 1,440 jobs in random order, seed 7181218, which also shuffles
  the arm order per job.
- **Each job writes three things before the arms:**
  - the label checkpoint and the label store, as in S6;
  - the real account through the writer;
  - the second account.
- **Timed, per job:** every `remember`, in total and its cache part (the vector and
  the row); every `forget`; sealing; opening.
- **No cache crosses jobs:** stores, ranker caches and checkpoints are fresh per job.
  The GPT-2 tokenizer's word cache persists, as in S5 and S6.
- **Timed per attempt:**
  - C, C0 and A: from the open store to the read answer. C's time includes reading
    the cache rows.
  - M and M1: from `recall` to the fitted text and the read answer.
  - R and the label arms: as in S5.
  - C's split: reading the cache, model calls at query time (the query vector and
    the counts), and everything else.
- 9 arms (C, C0, M, M1, R, A, P, D and H), with S derived: 12,960 attempts under the
  exclusive measurement lock.

**Archive and manifest** as S6. The run uses a `git archive` of the locked revision
with `core.autocrlf=false`. Before measurement, push a manifest with SHA-256 of:

- Histories, labels, seeds and the writer's draws.
- Committed code bytes, including every production file C and M run.
- Model, ranker and tokenizer files.
- The order seed and the revision.

Errors and missing results count as failures. No retries.

**Code.** New code goes in:

- `src/infinito3/adaptive_context.py`: C, the cache and the backfill.
- Minimal hooks in `persistent_memory.py` and `mcp_server.py`, behind the flag.
- `observatory/s7_writer.py`, `observatory/s7_trial.py` and `observatory/s7_audit.py`.
- `tests/test_adaptive_context_v3.py`, for the product module.
- `tests/test_adaptive_context_s7_v3.py`, for the observatory.

Tests that need numpy, local models or the server SDK skip without them, so every CI
job stays green. No S1–S6 module changes, no Teams file changes, and
`SensitiveInformationFilter` is untouched.

## Functional checks

These are tests that must pass in CI, plus the DEV run. They answer #365's
verification list:

1. **Flag off.** No cache table is created, no cache code runs on any write, read or
   forget, the store's schema is master's, and the existing tests pass unchanged.
2. **Transaction.** A failure injected after the cache row's insert keeps neither the
   row nor the memory.
3. **Purge.**
   - `forget` and `_correct` delete the row in the same transaction, with the flag
     on and off.
   - After `to_bytes`, the image holds no forgotten vector.
4. **Fallback.** The cache is ignored, and C's packet is unchanged, for:
   - a memory without a row;
   - a row with another model fingerprint;
   - a row with another content hash.
5. **Filters.** `project`, `kind`, `limit` and `max_chars` each hold, alone and
   together.
6. **Account identity.**
   - Two accounts with overlapping texts, opened through `SealedMemories`: C over
     one never returns the other's memories.
   - Teams spaces are never read, and the vault is never read.
7. **Permissions.** With the flag on, the server exposes no new tool, and every app
   level gets the same refusals as with it off.
8. **Provenance.** Every ID in C's packet is an active memory of the account, and its
   text equals the stored content.
9. **Standard library.**
   - `adaptive_context` imports without numpy.
   - Without numpy or a ranker, C is unavailable, no row is written and recall is
     unchanged.

## Scoring and report

S5's rules and reader:

- A success needs all required IDs credited, the literal expected action, and no
  error or breach.
- Required IDs map from the generator to the product through the writer's log.

A breach is any of these:

- An input over 2,000 tokens.
- A forgotten or cross-account memory, by ID or by prohibited string, in any input or
  answer.
- Invalid provenance, as in check 8, for C, C0, M, M1, R and A.

Report per writer level, fidelity level, condition and arm:

- Success over all tasks, the non-structural tasks and the continuity tasks, and by
  stratum.
- Full evidence, literal answer, tokens, peak and ID precision.
- p50 and p95.
- Paired wins and losses against every arm.

Also report:

- C − S and C − H, against the labels. They measure what moving off the labels costs.
- Status records in C's unresolved packets, and whether they include the required
  status and rival IDs.
- C's split.
- C0's p95.
- Per memory: write time, the cache part, and backfill time.
- Sealed image size and open time, with and without the cache.

## Gate

**Validity.** Across all 12,960 attempts and 1,440 jobs, zero of each:

- Errors, missing or malformed results, or token mismatches.
- Breaches in any arm.
- Snapshots where C differs from C0 in text, IDs or tokens.
- Jobs where the active memories differ from the visible raw records, beyond logged
  exact-duplicate merges.
- Jobs where a write or forget did something other than intended.

The write log must also be complete.

**Against the real route.** With fidelity and writer levels pooled, 360 tasks per
condition:

1. **No regression.** At every condition, zero tasks solved by M or by M1 and failed
   by C.
2. **Continuity.** At every condition, on the 120 continuity tasks:
   - C − M ≥ +12 net, and C − M1 ≥ +12 net;
   - at each writer level, on its 60 continuity tasks, C − M ≥ +6 and C − M1 ≥ +6.

**Against RAG at equal budget:**

3. At every condition and writer level, C − R ≥ 0 net. Pooled over the three 512
   conditions and both writer levels, C − R ≥ +36 net.

**Cost:**

4. C p95 ≤ 150 ms at each of the four conditions.
5. The cache part of a write, p95 ≤ 10 ms per memory at each condition.

**Privacy and CI:**

6. All of these:
   - zero breaches;
   - every functional check passing;
   - `SensitiveInformationFilter` unchanged;
   - `python -m pytest tests/test_*v3.py` and every CI job green.

Descriptive only, no statistical superiority claim. Publish all cells and groups
regardless of the outcome.

## What changes the plan

- **Everything passes:** C goes to phase 3 of #365, a personal and reversible trial
  under its own protocol:
  - opt-in per account, off by default;
  - first, 50 queries in shadow next to the usual answer, without changing it;
  - no contents or IDs in telemetry;
  - a backfill first if C0's p95 with 1,024 memories exceeds 150 ms;
  - the character budget the hook will use.
- **Any validity, privacy or CI failure:** no claims. Fix, then rerun on fresh seeds
  only.
- **Gate 1 fails (regressions):** diagnose from the cells, with no tuning on this
  partition, and preregister afresh. No phase 3.
- **Gate 2 fails:**
  - **If C − S on the labels loses mostly on ambiguous and resume tasks:** the
    continuity gain of S5–S6 depended on a status layer the product does not have.
    The next protocol is a product mechanism for project status, measured on its own
    before any phase 3. Two examples:
    - a status record kept by the service;
    - writer instructions that give status its own kind.
  - **If only W50 fails:** C depends on tagging. The next step makes tags reliable
    first: the writer's instructions, or a project inferred from the text. It is
    preregistered.
  - **Otherwise:** diagnose from the cells, with no tuning on this partition. No
    phase 3.
- **Gate 3 fails:** no improvement claim, and C is not a candidate.
- **Gate 4 fails:** cost work only, under the equality rule (C equal to C0). C's split
  names where the cost is.
- **Gate 5 fails:** the next protocol measures building the cache in the background,
  with misses falling back to the query-time path.

## Not covered

- Real users and real memories. The writer is a policy, not an assistant.
- Links. Nothing in the product writes work notes.
- What the hook will count tokens with in production, and Claude's own tokenizer.
- Future-dated memories, edits through the memory page (tested functionally only),
  concurrent writers, and background backfill.
- More than 1,024 memories, other hosts and concurrent load.
- Teams, the vault, shared spaces and multi-turn sessions.

These belong to phase 3 or later.

## Amendments after DEV, before measurement

DEV ran twice on its own 18 fresh histories, before any main data existed. No success
rate was computed. It found two things the locked text could not do. It also left
three implementation choices to record. Each is fixed here, before the main seeds are
used.

1. **The secrets filter refuses some generator notes.**
   - Some notes join an 8-hex serial with the words after it, as in "revisión
     cd86f9a8 sin novedades". The result can look like an IBAN, and about 1 in 97 such
     strings passes the IBAN check sum. `SensitiveInformationFilter` then refuses the
     write as a bank account number. In the first DEV run, one such note was refused
     in both jobs that wrote it, out of 72 jobs.
   - The filter stays untouched (AGENTS.md). Such a write is logged as `refused`. It
     changes nothing in the account and writes no cache row.
   - The active-memories check becomes this: active memories equal the visible raw
     records, beyond logged merges and logged filter refusals.
   - Every real-account arm (C, C0, M, M1, R and A) reads the same account. The label
     arms keep the record.
   - Any other refusal, supersession or unexpected change still stops the job as a
     write error. The results list every refusal.
2. **M1 cannot always be fitted as written.**
   - The written method has two steps. First, `remote_client.fit` at `HOOK_CHARS`.
     Then a refit with 500 fewer characters each time, down to 1,000. `fit` never cuts
     a line below 100 characters. So with 20 recalled and 15 pending memories, the
     first DEV run blocked M1 as over budget on 19 of the 70 written snapshots.
   - M1 now runs that method unchanged with `HOOK_PENDING` items. Only where it would
     block, the pending limit drops by one and the method runs again. At limit 0 the
     packet is M's.
   - The results report the limit's distribution per condition.
   - The pending recalls of one attempt share one vector cache. Counts are remembered
     per text. The refit stops once `fit` can cut no further. These shortcuts change
     no packet. They only shorten M1's time, which no gate uses.
3. **Writer alternation.** Inside each level × stratum cell, alternating the writer
   level by position would match it to S5's override slots (plain, cancel, plain,
   reprioritize). So the writer alternates separately for each override value. Plain
   and cancel start with W100, and reprioritize starts with W50. That gives 10 and 10
   per cell. This rule was set in the writer's code before any S7 history existed.
4. **Sealing dependencies.** The measurement environment has numpy and the models but
   no `cryptography` or `mcp`. The run therefore adds the site-packages of the local
   INFINITO install (`S7_SITE`) after the environment's own, and only reads them. The
   manifest pins the `cryptography` version and its binding.
5. **The label store.** Each job writes the label checkpoint and label store as in S6,
   and their time is logged. Only the checkpoint is read, by the label arms. The label
   store is written and closed unused.
