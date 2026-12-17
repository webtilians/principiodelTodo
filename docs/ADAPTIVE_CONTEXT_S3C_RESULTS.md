# S3-C — relevance or links vs semantic RAG without structural privilege

[Protocol](ADAPTIVE_CONTEXT_S3C_PROTOCOL.md) frozen e160085 after
[withdrawing S3-B](ADAPTIVE_CONTEXT_S3B_WITHDRAWN.md) d4f74dd. Code locked
c9ae84a, [manifest](ADAPTIVE_CONTEXT_S3C_MANIFEST.json) pushed 983d691 before
measurement. [All 1,536 attempts](ADAPTIVE_CONTEXT_S3C_CELLS.csv) and
[16 groups with strata, link conditions and paired differences](ADAPTIVE_CONTEXT_S3C_GROUPS.csv).

**Decision: L clears the preregistered gate and E does not.** L merits an
independent confirmation, not promotion. All of L's margin over R at 512-50 and
1,024-25 comes from the direct links the generator plants in half the tasks.
No production change. This synthetic partition is consumed. No human
adjudication or claim about live users.

## Exact action with required evidence

Non-structural tasks (switch, correction, forget, distractors), out of 64:

| Condition | R semantic | D persisted | L D+links | E relevance |
|---|---:|---:|---:|---:|
| 512 at 10% | 7 | 64 | 64 | 23 |
| 512 at 25% | 3 | 15 | 37 | 5 |
| 512 at 50% | 1 | 0 | 32 | 1 |
| 1,024 at 25% | 1 | 0 | 32 | 1 |

All 96 tasks: R 8, 3, 1, 1; D 92, 39, 24, 24; L 92, 61, 56, 56; E 50, 29, 25, 25.

## Gate

| Candidate | Net vs R, non-structural, 512 at 10/25/50% | 1,024 at 25% | D-solved tasks lost, 512 at 10/25/50% | Verdict |
|---|---|---:|---|---|
| L | +57 / +34 / +31 | +31 | 0 / 0 / 0 | pass |
| E | +16 / +2 / 0 | 0 | 42 / 14 / 0 | fail |

Zero errors, missing results, token mismatches, overflows, leaks or invalid
link provenance in 1,536 attempts. Independent GPT-2 recount matched every
input. Peak 2,000. Every failure lacked the required evidence. No attempt had
the evidence and then answered wrongly.

## What happened

- **D is recency within the project.** With overlap fixed to the project name,
  D orders target notes by date. At 512 at 10% the answer ranked 3–16 among
  visible target notes and D solved all 64 tasks. At 25%, D solved 12 of 13 tasks
  at ranks 11–20, 3 of 38 at ranks 21–30 and none above 30. At 50% the median
  rank was 47.5 (29–70) and D solved none. Density alone pushed the answer past
  the cutoff.
- **L adds exactly what the latest link points at.** At 25% it followed links in
  37 attempts, 22 of them to the answer. Those 22 are every direct-linked task D
  had missed. At 50% and at 1,024 it solved all 32 direct-linked non-structural
  tasks and none of the 32 stale or unlinked ones. Stale links added a superseded
  action and never displaced a solved answer, so L lost nothing against D.
- **R and E pick the wrong notes.** Embedding similarity to the query favors
  short notes that name the project and mention tasks over the dated action.
  The following is post hoc, at 512 at 10%. An R packet held 16 target notes on
  average, including 0.1 answers and 1.0 superseded actions. E packed 11.4
  task-related notes without a next step against D's 6.4, and included the answer
  in 0.4 of tasks against D's 1.0.
- **E vs D.** Dropping the map freed room: 5 map pointers per packet against D's
  17.3, all of E's from the ambiguous stratum. E packed more target notes, 31.8
  against 25.9 at 10%, but cosine ranking pushed the answer down. It lost 42
  D-solved tasks at 10% and 14 at 25%.
- **Structural strata.** In ambiguous, D, L and E scored 16/16 in every
  condition and R scored 0. The two tied statuses are the newest `current`
  records, so recency still protects them. R's literal ACLARAR in 10–11 of 16 is
  the free answer without evidence. In resume, D and L solved the 8 direct-linked
  tasks in every condition. They solved topical stale or unlinked sources only at
  10% (4/4). They never solved deep originals without a direct link (0/4). R
  solved one resume task, at 10%.
- **1,024 at 25% vs 512 at 50%.** Both conditions hold the same target notes;
  1,024 adds 512 other-project records. D, L and E were unchanged (24, 56, 25 of
  96) and R stayed at 1. R's raw coverage halved, from 10.3% to 5.1%.
- **R vs D.** On non-structural tasks D beat R at 10% (57 wins, 0 losses) and at
  25% (15 wins, 3 losses). At 50% R won one task and D won none.

## End-to-end p95 in milliseconds, nearest rank

| Condition | R | D | L | E |
|---|---:|---:|---:|---:|
| 512 at 10% | 669.0 | 130.6 | 131.1 | 130.6 |
| 512 at 25% | 663.4 | 318.4 | 318.5 | 254.8 |
| 512 at 50% | 662.6 | 637.1 | 640.4 | 550.8 |
| 1,024 at 25% | 1363.8 | 639.5 | 638.1 | 553.5 |

Reported, not gated. This is the unoptimized S1/S2 research code: D's cost grows
with target notes and R's with total records. S3-A owns cost. The checkpoint
write took 7.5–8.2 ms per job on average and is timed separately. One process,
one local host. The 17 python.exe processes listed at start and end include this
run. No other measurement lock was held.

## Limits

- **The margin is set by the generator.** Half the tasks carry a direct link by
  design, and L's gain over D equals the direct-linked tasks D missed. Link
  fidelity in real use is unknown.
- **R's collapse is specific to this wording.** Verbs never share a word with the
  query, and near-miss notes sit closer to it in embedding space than actions do.
  In S2, where verbs could match the query, R held 5 of 24 non-structural tasks
  at 1,024. Do not read this as R failing on natural dialogue.
- **The label is a recency rule.** The answer is the latest dated action, which
  favors D by definition of the task, not by layer.
- **Scope.** One synthetic generator, one machine, automatic scoring. The four
  conditions are repeated measures of the same 96 tasks, not replications.
  Descriptive only.
- **Post hoc.** Note-kind counts per packet were computed after the audit and did
  not affect the verdict.

## Next

Per protocol, keep traversal as a candidate. An independent L vs R confirmation
must vary link fidelity (the shares of direct, stale and missing links). It must
also use new note wording, including verbs that may share words with the query,
and keep the no-loss condition against D. A RAG baseline with recency inside the
project should be preregistered alongside it. No tuning on this partition.
Combine with S3-A's cost result before any beta.

## Audit

Runs SHA-256: b8719a0cb39aa36287dc614147df4c62a9415aa326a7c669e8a11cbd34106e2b.
Use a `git archive` of c9ae84a with `core.autocrlf=false`, the pinned S1 model
cache and the retained local outputs. Then run
`python -m observatory.s3c_audit audit ROOT MANIFEST`. The cells give the
anonymized task, condition, arm, stratum, link condition, source layer, outcome
and diagnostics. `rank` is the answer's recency rank among visible target notes.
In groups, `_R` and `_D` compare with those arms at the same condition, and
`_ns` restricts to non-structural tasks. DEV had 12 histories with their own
seeds, was used for validity only, showed E/D equivalence on 48 snapshots and
was never scored.
