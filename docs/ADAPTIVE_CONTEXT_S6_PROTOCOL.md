# S6 — write-time packer cache for the hybrid: cost under equality, and S5's gate on fresh seeds

Frozen 2026-12-18. Parent f860ec6 (master with S5 merged, #385). Isolated
observatory research. No production writes. Written before any S6 code or data.
One run answers two questions: the cost fix S5's protocol called for, and whether
S5's accuracy result holds on fresh seeds.

## Question and baselines

S5's H passed every accuracy check, the link rule and both milestone accuracy
checks. It missed the #365 cost bar at one condition: p95 151.41 ms with 1,024
memories, against 150. H embeds the query and every visible raw record on every
attempt, 1,025 texts at 1,024. Timings from S5 at 1,024:

| Arm | p95 ms | Embeds every record per attempt |
|---|---:|---|
| P | 141.66 | yes |
| H | 151.41 | yes |
| L | 47.93 | no |
| D | 37.35 | no |

Each record's embedding and its per-entry GPT-2 counts do not depend on the query.
S5's protocol allows only cost work on the packer, under the equality rule. So:

1. **Cost.** If that per-record work is done once, when the memory is written,
   does H's p95 drop to ≤ 150 ms at every condition? The packets must stay byte
   for byte H's, and the write must cost ≤ 10 ms per memory.
2. **Replication.** Does S5's accuracy result, gates 1–6 and the link rule, hold
   on fresh seeds?

Baselines:

- **H**, S5's code unchanged: the equality reference and the cost baseline.
- **R**: RAG at equal budget.
- **M**: the real MCP route.
- **A, P, D and L**: as in S5.

## Arms, locked before data

A, M, R, P, D, L and H run exactly as in S5, from `observatory/s5_arms.py` at
f860ec6. One new arm:

- **W**: S5's `hybrid` function, unchanged. Only the two model calls it receives
  are replaced:
  - **`encode`.** The query is encoded at query time. Every other text is read
    from the cache. The call returns the float32 array the batch call would, in
    the same row order. A text missing from the cache is an error.
  - **`count`.** If the string is an entry body followed by `"},{"` or `"}]}"`,
    the count is read from the cache. Any other string is counted at query time:
    the prefix, the packet head, the packer's final recount and the input.

  Everything else is S5's code: order, project resolution, links, the fast
  packer with its lower bound and final recount, and the envelope.

**The cache, built at write time.** For each visible raw record of the job, one
record at a time in chronological order:

1. `encode([text])`, stored as the bytes of its float32 row.
2. Count the entry body `_json({"id": id, "text": text})[2:-2]` followed by
   `"},{"`, and again followed by `"}]}"`.
3. Insert one row (ID, text, vector bytes, two counts) into a `packer_cache` table
   in the job's SQLite checkpoint. Do not commit.

The three steps together, per record, are the **per-memory write cost**. One
commit at the end of the job is timed and reported separately.

**W's timed attempt** opens the job's database, reads the account's cache rows,
builds the two lookups, runs `hybrid` and reads the answer. Reading the cache is
part of W's time. W also records how that time splits:

- Reading the cache.
- Model calls at query time: the query embedding and the uncached counts.
- Everything else.

**Exactness.**

- The model computes each text's vector on its own, in float32. On public
  strings, a text encoded alone gave the same bytes as its row in a batch.
- The cached counts are the same calls on the same strings.

W must therefore equal H byte for byte on every snapshot: text, IDs, tokens and
links. DEV checks every cached vector and count. The run checks W against H.

## Equality checks

- **In the run.** W equals H on all 1,440 snapshots. Both arms run in every job.
- **Untimed pass after the run.** S5's `compare`, unchanged, on every snapshot:
  - Fast P equals S4 `project_rag`.
  - H equals the reference H.
  - H without links equals P on resolved snapshots.
  - D and L equal S2 D and S3-B L.

Derived S is computed as in S5.

## Workload: S5's generator and reader, fresh secret seeds

`observatory/s5_histories.py` and `observatory/s5_reader.py` are unchanged:

- 360 histories: three link-fidelity levels × six strata × 20.
- The same exact link and override counts, controls and assertions.
- The same four conditions: 512 raw records at 10, 25 and 50% target density,
  and 1,024 at 25%. **No total adds 512 at 50% and 1,024 at 25% together.**

S5's wording is kept. H was locked before S5's data existed, W changes no
decision of H, and nothing was tuned on S5's data. The seeds are new, and the
seeds of S1–S5 (DEV and main) and of the earlier Codex work folder are checked
and never reused.

## DEV and execution

DEV: 18 histories, one per level and stratum, with their own fresh seeds. DEV is
used only for:

- S5's DEV checks: crashes, budget, leaks, provenance, generator invariants, P
  equal to R without a match, every equality check and M's loading and fitting.
- Every cached vector equal, in bytes, to the record's row in H's batch call on
  that snapshot.
- Every cached count equal to a direct count.
- W equal to H on every DEV snapshot.

No success rate is computed on DEV. Nothing changes once measurement data exists.

**Run.**

- One local process, with OMP and OpenBLAS threads at 1. Models are warmed once
  on the public history "public-warmup-S6".
- 360 × 4 conditions = 1,440 jobs in random order, seed 6181218, which also
  shuffles the arm order per job.
- Each job writes three things once, before the arms, each timed separately:
  - the fresh SQLite checkpoint;
  - M's fresh store;
  - W's cache.
- Wall time per attempt includes retrieval, embedding and reading.
- No cache crosses jobs. W's cache lives in the job's temporary database and is
  deleted with it.
- 8 arms, 11,520 attempts, under the exclusive measurement lock.

**Archive and manifest** as S5. The run uses a `git archive` of the locked
revision with `core.autocrlf=false`. Before measurement, push a manifest with
SHA-256 of:

- Histories, labels and seeds.
- Committed code bytes, including the S5 modules S6 runs and the production
  files M runs.
- Model files, and S5's ranker folder.
- The order seed and the revision.

Errors and missing results count as failures. No retries. Tests that need numpy
or local models skip without them, so CI stays green.

New code goes in:

- `observatory/s6_cache.py`: the cache and W.
- `observatory/s6_trial.py`: schedule, cache build and equality.
- `observatory/s6_audit.py`: audit and gate.
- `tests/test_adaptive_context_s6_v3.py`: tests.

No S5 module changes.

## Scoring and report

S5's rules and reader. Report as S5 does, per level, condition and arm, with W
added. Also report:

- Per-memory write cost: p50 and p95 per condition. The commit per job and the
  bytes per memory.
- W's time split, W/H, W/A and W/M p95 ratios, and H's own p95. H's p95 repeats
  S5's cost measurement.

## Gate

**Validity.** Across all 11,520 attempts, zero of each:

- Errors, missing or malformed results, or token mismatches.
- Overflows, leaks or invalid provenance.
- Snapshots where W differs from H.
- Differences in S5's equality pass.

**Replication of S5, on fresh seeds.** Read on H's outcomes, which equal W's when
the run is valid. Thresholds unchanged:

- At each fidelity level, gates 1–4: H − P and H − L ≥ 0 at each condition, and
  ≥ +36 pooled over the 512 conditions. At each 512 condition, zero losses on
  tasks both P and L solve.
- At each level, the link rule: H − S on resolved tasks ≥ 0 at each 512
  condition and > 0 pooled.
- Levels pooled:
  - Gate 5: zero tasks M solves and H fails.
  - Gate 6: H − M ≥ +12 on the 120 continuity tasks at each condition.

**Cost.**

7. W p95 ≤ 150 ms at each of the four conditions, as in S5.
8. Per-memory write cost p95 ≤ 10 ms at each condition. At that bar, a turn that
   writes 15 memories adds at most the 150 ms read bar. Set here, before any S6
   timing exists.

Descriptive only, no statistical superiority claim. Publish all cells and groups
regardless of the outcome.

## What changes the plan

- **Everything passes:** H with its write-time cache is the candidate for phase 2
  of #365. The phase-2 protocol integrates it, isolated and behind a flag, on the
  real write path:
  - The cache row is written with each memory, in the same transaction.
  - It is deleted or rewritten when the memory is forgotten or edited.
  - Memories that predate the cache fall back to H's query-time path.

  Phase 2 compares it with the real MCP route and with RAG at equal budget,
  covering filters, account identity, untagged memories and how status records
  map to memory kinds. No production change from S6 itself.
- **Validity passes and a replication check fails:** S5's accuracy result does
  not hold on fresh seeds. H is not a candidate, whatever its cost. Read the
  failing check against S5's "What changes the plan", with no tuning on this
  partition.
- **Replication passes and gate 7 fails:** the cache is not enough. H does not go
  to phase 2. W's time split names the rest of the cost. A new cost protocol
  needs a cause in that split that the cache does not already address.
- **Gate 7 passes and gate 8 fails:** too much cost moves inline into the write.
  The next protocol measures building the cache in the background, with misses
  falling back to H's query-time path.
- **Any safety, execution or equality failure,** W against H included: no claims.
  Fix, then rerun on fresh seeds only.

## Not covered

- Real or untagged memories, the real write path and its transaction, and
  memories with no cache row.
- Cache invalidation: here a record's text never changes, and only visible raw
  records are cached.
- More than 1,024 memories, other hosts and concurrent load.
- The GPT-2 tokenizer's own word cache persists across jobs for every arm, as it
  did in S5. W's cache build runs before the arms of each job, so every arm of
  that job sees the same warmed tokenizer.
- Live users, human adjudication, and link fidelity in real use.

These belong to phase 2 of #365 or later.
