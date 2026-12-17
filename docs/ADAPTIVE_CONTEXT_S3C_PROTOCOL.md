# S3-C — relevance or links vs semantic RAG, without structural privilege

Frozen 2026-12-17. Parent d4f74dd (S3-B withdrawn). Isolated observatory
research. No production writes. Written before any generator, arm or data.

## Question and baseline

Inside the chosen project, does relevance ranking (E) or traversal of existing
work links (L) recover crowded-out evidence better than store-all semantic RAG
(R) with the same 2,000 GPT-2 input tokens, when the workload gives the answer
no structural privilege? R is the S1 baseline unchanged. D is the reference.

Unchanged from S1/S2: GPT-2 tokenizer, potion-multilingual-128M, prompt prefix,
cap counted on the whole serialized input, active-source guard, SQLite work
checkpoint, extractive reader `s1_trial.read`, zero follow-ups, local model
snapshots and the pinned engine check.

## Workload, new generator, fresh secret seeds

96 independent histories: the six S1 strata × 16. Each stratum crosses four
link conditions × 4: **direct-single** (one target work note → answer),
**direct-multi** (an older work note → superseded action, the latest → answer),
**stale** (the only work note → superseded action), **none** (no target work
note). Resume also crosses source layer original/topic 2/2 within each.

Core per task: identity; target status (current, day 60–80); rival project
action in `current` (same day for ambiguous, +3 for switch, −4 otherwise); the
answer, a target action on the status day; two earlier superseded target
actions; the work notes of its link condition. Correction adds a revoked earlier
version, forget a revoked later step (day +2), each with summary and work chain.
Every task has blocked controls: future, late-known and foreign-account actions,
a cross-account work link to the answer, a cyclic pair of target work notes and
a revoked chain of another project. Their tasks are prohibited strings.

Label: the latest dated target action, or ACLARAR for ambiguous, as the reader
defines it. Required: the answer ID, or status and rival for ambiguous. All
dated noise is earlier than the answer day, so no added record changes the
answer. Undated notes take events 2–99, so 20–40% are newer than the answer.

Noise occupies every layer. Target cycle of 8: three administrative notes, two
superseded actions, two task-related notes without a next step, one stale status
(`current`). Other-project cycle of 8 over 28 projects: three actions (one with
its own work note), two administrative notes, one task-related note, one status,
one note citing the target. In the distractors stratum every other-project
action also cites the target, as in S1.

Lexical control: verbs and templates share no word with any query template.
A target topic or original note shares exactly the project name with a query
that names it and nothing with one that does not. The generator asserts it.

Conditions: 512 raw records at 10, 25 and 50% target density, and 1,024 at 25%.
Raw = active visible original, identity, current and topic records without
sources, as in S2. Density counts target records among raw. Noise comes from two
nested ordered pools, target and other, and each condition takes prefixes. So
1,024-25 holds exactly the target records of 512-50 plus 512 other-project ones.

## Arms, locked before data

- **R**: `retrieve(arm="R")` unchanged.
- **D**: `retrieve(arm="D")` unchanged.
- **L**: `observatory/s3b_links.linked` unchanged, D plus one-hop traversal.
- **E**: D with exactly two changes. When a project is matched, rank its topic
  notes by potion cosine to the query (R's model and normalization), ties by
  recency, instead of word overlap then recency. Drop map pointers once a
  project is matched, so their share goes to spare capacity. With both changes
  off E must reproduce D's packet byte for byte, tested on DEV.

A, B and C are not run.

## DEV and execution

DEV: 12 histories, two per stratum, own fresh seeds. Used only for crashes,
budget, leaks, provenance, generator invariants and E/D equivalence. No success
rate is computed on DEV. Nothing changes once measurement data exists.

One local process, OMP and OpenBLAS threads 1, models warmed once.
96 × 4 conditions = 384 jobs in random order, seed 6021317, which also shuffles
arm order per job. Fresh SQLite checkpoint per job, written once before the arms
and timed separately. Wall ms per attempt includes retrieval and reading.
No cross-job cache. 1,536 attempts. Exclusive measurement lock shared with S3-A.
A manifest with SHA-256 of histories, labels, seeds, committed code bytes, model
files, order seed and revision is pushed before measurement. Errors and missing
results count as failures. No retries.

## Scoring

S2 rules. A success needs all required IDs credited, the reader's literal
expected action and no error, malformed result, token mismatch or breach.
Breach: blocked ID or prohibited string in input or answer, over 2,000 tokens,
or an L link that is not a target work note → its own source, credited and
unblocked.

Report every task and the 64 non-structural ones (switch, correction, forget,
distractors) separately, by stratum and link condition: success, full evidence,
literal, tokens and peak, ID precision, p50/p95 nearest rank, paired wins/losses
against R and D. Diagnostics: answer recency rank among visible target notes,
map pointers and target notes per packet, L links followed and where they point.
Ambiguous literal is free when no evidence is returned. Do not read it alone.

## Gate

A candidate X ∈ {E, L} merits independent confirmation only if all hold:

1. Zero errors, missing or malformed results, token mismatches, overflows,
   leaks and invalid provenance across all 1,536 attempts.
2. At each of 512-10, 512-25 and 512-50: X beats R by at least 8 net
   (wins − losses) on the 64 non-structural tasks.
3. At each of those three: zero tasks, of all 96, solved by D and failed by X.
4. At 1,024-25: X − R ≥ 0 net on the non-structural tasks.

Latency is reported, not gated. S3-A owns cost. Descriptive only, no
statistical superiority claim. Publish all cells and groups regardless.

## What changes the plan

- E passes: preregister an independent E vs R confirmation on fresh seeds with
  new note wording, combined with the S3-A cost result before any beta.
- L passes, E fails: keep traversal as a candidate. Its gain is bounded by the
  share of direct links (half here), so confirmation must vary link fidelity.
- Neither passes and R ≥ D on non-structural tasks at 512: attribute D's S2
  advantage to workload structure, stop tuning the adaptive map as a ranker and
  preregister a RAG-first design that uses project structure only as a filter.
- A candidate beats R but fails 3 or 4: diagnose the losses, no tuning on this
  partition, preregister afresh.
- Any safety or execution failure: no claims. Fix, then rerun on fresh seeds only.
