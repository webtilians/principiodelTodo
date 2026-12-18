# S6 — write-time packer cache for the hybrid, and S5's gate on fresh seeds

[Protocol](ADAPTIVE_CONTEXT_S6_PROTOCOL.md) frozen e091daa on master f860ec6.

- Code locked at 5ed2c0c.
- [Manifest](ADAPTIVE_CONTEXT_S6_MANIFEST.json) committed 4a5299d at 00:42:28Z and on
  origin at 00:42:31Z, before the measurement lock was taken at 00:42:38Z. The lock was
  held until 01:29:39Z, and the run itself took 46 min 59 s.
- [All 12,960 cells](ADAPTIVE_CONTEXT_S6_CELLS.csv): 11,520 attempts plus the derived S.
- [Groups](ADAPTIVE_CONTEXT_S6_GROUPS.csv): fidelity level or all levels, by arm and
  condition, with paired differences.

**Decision: every gate passes.** W is H with each memory's embedding and per-entry
token counts computed when the memory is written. The results:

- W returned H's packets byte for byte on all 1,440 snapshots.
- W's p95 is 31.59 ms with 1,024 memories and about 20 ms with 512, against a bar of
  150 ms. That is 0.29–0.34 of H's time in the same run.
- Writing the cache costs 0.36–0.39 ms per memory at p95, against a bar of 10 ms.
- S5's accuracy result holds on fresh seeds:
  - gates 1–4 and the link rule at every fidelity level;
  - gates 5 and 6 with levels pooled.

By protocol, H with its write-time cache is the candidate for phase 2 of #365. There is
no production change. This synthetic partition is consumed.

One caveat comes first. **H itself ran at 108.15 ms p95 with 1,024 memories here, under
the bar.** In S5 it ran at 151.41 ms, with the same code. Every arm ran faster on the
host this time, so S5's 1.41 ms miss was within run-to-run variation. What the cache
adds is margin and a flatter growth with memory count. It is not what crosses the bar
in this run.

## Exact action with required evidence

All 120 tasks per fidelity level. W equals H on every snapshot, so their outcomes are
the same:

| Fidelity, direct/stale/missing | Condition | A recall | M MCP hook | R semantic | P project recency | D fast | L D+links | S P+status | H hybrid | W H+cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 75/15/10 | 512 at 10% | 2 | 2 | 13 | 100 | 117 | 117 | 120 | 120 | 120 |
| 75/15/10 | 512 at 25% | 0 | 0 | 3 | 80 | 56 | 74 | 100 | 118 | 118 |
| 75/15/10 | 512 at 50% | 0 | 0 | 0 | 15 | 34 | 58 | 35 | 76 | 76 |
| 75/15/10 | 1,024 at 25% | 0 | 0 | 0 | 15 | 34 | 58 | 35 | 76 | 76 |
| 50/25/25 | 512 at 10% | 2 | 4 | 12 | 100 | 113 | 114 | 120 | 120 | 120 |
| 50/25/25 | 512 at 25% | 0 | 2 | 6 | 89 | 52 | 70 | 109 | 116 | 116 |
| 50/25/25 | 512 at 50% | 0 | 0 | 4 | 18 | 32 | 54 | 38 | 64 | 64 |
| 50/25/25 | 1,024 at 25% | 0 | 0 | 4 | 18 | 32 | 54 | 38 | 64 | 64 |
| 25/25/50 | 512 at 10% | 2 | 4 | 12 | 100 | 111 | 111 | 120 | 120 | 120 |
| 25/25/50 | 512 at 25% | 0 | 0 | 3 | 79 | 50 | 60 | 99 | 102 | 102 |
| 25/25/50 | 512 at 50% | 0 | 0 | 1 | 13 | 32 | 40 | 33 | 49 | 49 |
| 25/25/50 | 1,024 at 25% | 0 | 0 | 0 | 13 | 32 | 40 | 33 | 49 | 49 |

All 360 tasks, levels pooled, at 512-10 / 512-25 / 512-50 / 1,024-25, with S5's result
on its own seeds for comparison:

| Arm | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% | S5 |
|---|---:|---:|---:|---:|---|
| A | 6 | 0 | 0 | 0 | 4 / 0 / 0 / 0 |
| M | 10 | 2 | 0 | 0 | 3 / 1 / 0 / 0 |
| R | 37 | 12 | 5 | 4 | 27 / 7 / 1 / 1 |
| P | 300 | 248 | 46 | 46 | 300 / 253 / 39 / 39 |
| D | 341 | 158 | 98 | 98 | 342 / 157 / 100 / 100 |
| L | 342 | 204 | 152 | 152 | 343 / 200 / 153 / 154 |
| S | 360 | 308 | 106 | 106 | 360 / 313 / 99 / 99 |
| H | 360 | 336 | 189 | 189 | 360 / 329 / 180 / 180 |
| W | 360 | 336 | 189 | 189 | — |

The 1,024 condition holds the target records of 512 at 50%, so the two are not added.

## Gate

**Validity.** All clean:

- Zero errors, missing results, token mismatches, overflows, leaks or invalid link
  provenance in 11,520 attempts. An independent GPT-2 recount matched every input.
- Peak 2,000 tokens (M 1,254, A 437).
- W equal to H on all 1,440 snapshots: text, IDs, tokens and links.
- The untimed pass compared 6,960 packets, all identical:
  - Fast P against S4 `project_rag`.
  - H against its full-recount reference.
  - H without links against P on the 1,200 resolved snapshots.
  - Fast D/L against S2 D and S3-B L.
- In no arm did an attempt hold the required evidence and then answer wrongly.
- The write log is complete: 1,440 jobs, 921,600 cached records.

**Replication of S5, gates 1–4.** Read on H, which W equals:

| Fidelity | H − P net, 512 at 10/25/50% | H − L net, 512 at 10/25/50% | Pooled vs P / L, need ≥ +36 | Lost tasks P and L both solve | 1,024: vs P / L | Verdict |
|---|---|---|---|---|---|---|
| 75/15/10 | +20 / +38 / +61 | +3 / +44 / +18 | +119 / +65 | 0 / 0 / 0 | +61 / +18 | pass |
| 50/25/25 | +20 / +27 / +46 | +6 / +46 / +10 | +93 / +62 | 0 / 0 / 0 | +46 / +10 | pass |
| 25/25/50 | +20 / +23 / +36 | +9 / +42 / +9 | +79 / +60 | 0 / 0 / 0 | +36 / +9 | pass |

S5's pooled margins were +113 / +56, +91 / +57 and +73 / +60.

**Links.** On resolved tasks, H − S net at 512 at 10/25/50%. The rule needs ≥ 0 at
each condition and > 0 pooled:

| Fidelity | H − S on resolved | Pooled | S5 pooled | Rule |
|---|---|---:|---:|---|
| 75/15/10 | 0 / +18 / +41 | +59 | +53 | pass |
| 50/25/25 | 0 / +7 / +26 | +33 | +31 | pass |
| 25/25/50 | 0 / +3 / +16 | +19 | +13 | pass |

S, which is P plus status records without links, again loses to L at 50% density: −23,
−16 and −7. S is not a candidate.

**Milestone #365 and the S6 cost gates**, levels pooled, 360 tasks per condition:

| Check | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% | Result |
|---|---:|---:|---:|---:|---|
| 5. Tasks M solves and H fails | 0 | 0 | 0 | 0 | pass |
| 6. H − M net on 120 continuity tasks, need ≥ +12 | +119 | +113 | +94 | +94 | pass |
| 7. W p95 ms, need ≤ 150 | 20.64 | 20.64 | 19.77 | 31.59 | pass |
| 8. Write cost per memory, p95 ms, need ≤ 10 | 0.39 | 0.39 | 0.36 | 0.37 | pass |
| H p95 ms, S5's measurement repeated (not gated) | 63.81 | 61.17 | 60.57 | 108.15 | — |

## Cost

p95 in milliseconds, nearest rank, 360 attempts per arm and condition, levels pooled:

| Condition | A | M | R | P | D | L | S | H | W | W / H | W / A | W / M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | 9.22 | 679 | 969 | 64.56 | 17.63 | 19.14 | 62.96 | 63.81 | 20.64 | 0.32 | 2.24 | 0.030 |
| 512 at 25% | 8.81 | 638 | 1,030 | 64.56 | 20.19 | 28.80 | 64.95 | 61.17 | 20.64 | 0.34 | 2.34 | 0.032 |
| 512 at 50% | 8.62 | 547 | 962 | 57.12 | 28.61 | 31.64 | 57.43 | 60.57 | 19.77 | 0.33 | 2.29 | 0.036 |
| 1,024 at 25% | 17.20 | 1,277 | 1,944 | 112.38 | 31.78 | 37.69 | 109.48 | 108.15 | 31.59 | 0.29 | 1.84 | 0.025 |

W's p50 is 13.4–13.6 ms with 512 records and 21.99 ms with 1,024. H's p50 is 44–46 ms
and 84 ms.

**Where W's time goes**, p50 / p95 in milliseconds. The p95s of the parts do not add
up to the p95 of the whole:

| Condition | Reading the cache | Model calls at query time | Everything else | W |
|---|---|---|---|---|
| 512 at 10% | 2.17 / 3.51 | 3.57 / 5.98 | 7.54 / 11.40 | 13.49 / 20.64 |
| 512 at 25% | 2.19 / 3.80 | 3.59 / 5.76 | 7.53 / 11.62 | 13.61 / 20.64 |
| 512 at 50% | 2.16 / 3.84 | 3.54 / 5.45 | 7.45 / 10.75 | 13.40 / 19.77 |
| 1,024 at 25% | 3.62 / 5.57 | 3.69 / 5.97 | 14.41 / 20.13 | 21.99 / 31.59 |

The model calls left at query time are the query embedding and the uncached counts.
They cost the same with 512 and 1,024 memories. "Everything else" is S5's code: order,
project resolution, links and the fast packer.

**The write.** Each memory's encode, two counts and insert, timed one record at a time
in chronological order:

| Condition | Jobs | Records cached | Per memory p50 / p95 / max ms | Commit per job p50 / p95 ms | Whole cache per job p50 / p95 ms | Bytes per memory |
|---|---:|---:|---|---|---|---:|
| 512 at 10% | 360 | 184,320 | 0.24 / 0.39 / 3.39 | 5.26 / 7.16 | 132 / 175 | 1,040 |
| 512 at 25% | 360 | 184,320 | 0.24 / 0.39 / 2.97 | 5.27 / 7.14 | 131 / 178 | 1,040 |
| 512 at 50% | 360 | 184,320 | 0.23 / 0.36 / 5.48 | 5.27 / 7.29 | 128 / 168 | 1,040 |
| 1,024 at 25% | 360 | 368,640 | 0.24 / 0.37 / 2.85 | 7.07 / 9.75 | 254 / 340 | 1,040 |

- **Bytes per memory.** The 1,040 bytes are the 1,024-byte float32 vector plus the two
  counts. The cache table here also holds the text and the entry body, which repeat
  the memory and are not counted.
- **The whole cache per job** is a cold build of every record at once. Production
  pays only one memory's share per write.
- **Timed separately**, means: the checkpoint write takes about 9 ms. Loading M's
  store takes 36 ms with 512 records and 73 ms with 1,024.

**The host ran faster than in S5.** p95 with 1,024 memories, same code for every arm
but W:

| Arm or step | S5 | S6 |
|---|---:|---:|
| A | 17.44 | 17.20 |
| D | 37.35 | 31.78 |
| L | 47.93 | 37.69 |
| P | 141.66 | 112.38 |
| H | 151.41 | 108.15 |
| M | 1,349 | 1,277 |
| R | 2,549 | 1,944 |
| Loading M's store, mean | 87 | 73 |

The cause is not identified.

- **Position in the job is not the cause.** The arms that embed and count the same
  records ran first or later in a random order within each job. In both runs, H was no
  faster after one of them than before it:
  - S5: p95 145.4 ms when H ran first (68 jobs), 155.4 ms when it ran later (292 jobs).
  - S6: 99.7 ms (63 jobs) and 109.8 ms (297 jobs).
- **So warming in the job is not the cause.** In S6, W's cache build runs before every
  arm and warms the GPT-2 word cache. The position check suggests this warming does not
  explain H's faster time.
- **What else differs between the runs:** the seeds, and W with its cache build in
  every job.

## What happened

- **The cache removes the per-record model work and keeps the packets.**
  - At 1,024, W's p95 is 31.59 ms against H's 108.15.
  - From 512 to 1,024 memories at 25% density, H's p95 grew by 47 ms (61.17 to 108.15)
    and W's by 11 ms (20.64 to 31.59).
  - What still grows with memory count:
    - Reading the cache: 2.2 to 3.6 ms at p50.
    - S5's own code: 7.5 to 14.4 ms at p50.
- **W costs about what D and L cost, with H's accuracy.**
  - At 1,024: W 31.59, D 31.78, L 37.69.
  - With 512: W 20 ms, against D 18–29 and L 19–32.
  - W's p95 is 2.5–3.6% of the real MCP route's.
- **Writing is cheap.**
  - 0.24 ms per memory at p50 and at most 5.48 ms in 921,600 writes.
  - One commit per job took 5–10 ms. In phase 2 the cache row goes in the memory's own
    transaction.
- **S5's accuracy result holds.**
  - H solved 360, 336, 189 and 189 of 360, against 360, 329, 180 and 180 in S5.
  - At 512 at 25%, H won 134 tasks against L and lost 2. At 512 at 50%, it won 44 and
    lost 7.
  - Against P, H won 60, 88 and 143 at the three 512 conditions, with no loss.
  - H lost no task that both P and L solve, in any condition.
- **Status records and links behave as in S5.**
  - H and S solved 60 of 60 ambiguous tasks in every condition, against P 0.
  - On resume, H solved 60, 54, 34 and 34 of 60, against P 60, 50, 11 and 11, and L 43,
    37, 17 and 17.
  - H followed 215 authorized links per condition: 150 to the answer and 65 to older
    actions, as in S5.
- **High density is still the weak spot.**
  - At 512 at 50%, H solved 95 of 240 NS tasks. Every failure lacked required evidence.
    The median recency rank of the answer among NS failures was 35 (31 in S5).
  - NS cancel solved 9 of 60 and reprioritize 12 of 60.
  - In 84 of the 117 failed override tasks, NS and resume, the override note was not
    in the packet.
- **The real MCP route solved almost nothing.** M solved 10, 2, 0 and 0 of 360, and R
  solved 37, 12, 5 and 4.
- **1,024 at 25% against 512 at 50%.** Every arm but R gave identical outcomes on every
  task in both conditions. R differed on one task.

## Limits

- **Scope.** One synthetic generator family (S5's, unchanged), one machine and
  automatic scoring. The four conditions are repeated measures of the same 360 tasks.
  Descriptive only.
- **Labels.** As in S5, H reads project tags and the `current` status layer from the
  generator. Untested on real memories.
- **The cache.**
  - It was built once per job from visible raw records whose text never changes.
  - Untested, as the protocol states:
    - the real write path and its transaction;
    - edits and forgets;
    - memories with no cache row;
    - concurrent writers.
  - The cache here is keyed by text. Phase 2 keys it by memory.
- **Exactness.**
  - It depends on the model encoding each text alone, in float32. DEV checked 46,080
    cached vectors byte for byte, and their counts. The run checked W against H on
    every snapshot.
  - A change of model or library version makes the cache stale.
- **Cost.**
  - Single host, one process. The host ran faster than in S5 for every arm, for a
    reason not identified. A single run's p95 for H is therefore not stable to a few
    milliseconds.
  - W's margin does not depend on that. It is 118 ms at 1,024, and W is a third of H
    in the same run.
  - Process listings at the start and end show the same seven idle Python services.
    CPU load was 7% before and 3% after.
  - Writes were timed in a loop with the model loaded and warm. A lone write in a cold
    process may pay more.
- **Link fidelity** levels are design shares, not measured in real use.
- **Post hoc.** These were tabulated after the audit and did not affect the verdict:
  - the S5 comparison and the host table;
  - the position check;
  - the loss breakdowns.

## Next

By protocol, H with its write-time cache is the candidate for phase 2 of #365. The
phase-2 protocol integrates it, isolated and behind a flag, on the real write path:

- The cache row is written with each memory, in the same transaction.
- It is deleted or rewritten when the memory is forgotten or edited.
- Memories that predate the cache fall back to H's query-time path.

Phase 2 compares it with the real MCP route and with RAG at equal budget. It covers:

- filters;
- account identity;
- untagged memories;
- how status records map to memory kinds.

It needs its own preregistration. Two things stay open from S5:

- The real fidelity of the links. In live use a writer such as MAM would produce them,
  and MAM-S1.7B was rejected on 17/12.
- High-density overrides.

Nothing in production changes from S6.

## Audit

SHA-256 of the outputs:

| File | SHA-256 |
|---|---|
| runs | 5c183c2cbd8aa3c722eb9b2c798f0322677e8dee696d41c90a74d3b226f7e8d0 |
| writes | 6524e2b524f8344dd97102da31b7584f166b91c13ad45dc1ec7a914cfe9a1d77 |
| cells CSV | faff572404290be0abb3eb0dd4bee71877343182d354865a6917396a6bdfe31d |
| groups CSV | e3bec817d86264941a090b7bdf64c8eb6bd9d486b32c26135c2711ece7e270af |
| equality log | d3c42d16dde03b32c06b9bc7c7d360151b74e69bebe15fb167c59f2a120e1d1e |
| gate | d98c68df3c8ddaec0f1574cf9ae3278174ae74104c62fcc65471124f5e7c1408 |

To reproduce the audit:

1. Make a `git archive` of 5ed2c0c with `core.autocrlf=false`.
2. Set `S1_MODEL_CACHE` to the pinned model cache and `S5_RANKER` to a ranker folder
   written by `python -m observatory.s5_trial ranker FOLDER`. Its files are hashed in
   the manifest.
3. Run `python -m observatory.s6_trial equality ROOT MANIFEST`.
4. Run `python -m observatory.s6_audit audit ROOT MANIFEST`.

The cells hold S5's fields. W's rows add:

- `cache_ms`: the job's whole cache build.
- `read_ms`, `model_ms` and `rest_ms`: the split of W's time.

S rows copy P's cell on resolved snapshots and H's on unresolved ones. The groups hold
S5's fields, plus:

- `cache_ms`.
- p50 and p95 of each part of W's split.
- `wins_W` and `losses_W`.

DEV had 18 histories with their own seeds. It was used for validity only:

- Zero invalid or breached attempts.
- P equal to R on 12 unmatched snapshots.
- W equal to H on 72 of 72 snapshots.
- 46,080 cached vectors and counts exact.
- 348 equality comparisons identical.

DEV was never scored, and its timings were not read.
