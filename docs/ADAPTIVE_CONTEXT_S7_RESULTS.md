# S7 — phase 2 of #365: the hybrid on the real write path, without evaluator labels

[Protocol](ADAPTIVE_CONTEXT_S7_PROTOCOL.md) frozen 78f3810 on master 55d810d. Its
amendments after DEV were appended in 51f6089, before the main seeds were used.

- Code locked at 51f6089.
- [Manifest](ADAPTIVE_CONTEXT_S7_MANIFEST.json) committed 0b69b90 at 16:47:33Z and on
  origin at 16:47:37Z, before the measurement lock was taken at 16:47:46Z. The lock was
  held until 22:26:00Z, and the run itself took 338 min 12 s.
- [All 14,400 cells](ADAPTIVE_CONTEXT_S7_CELLS.csv): 12,960 attempts plus the derived S.
- [Groups](ADAPTIVE_CONTEXT_S7_GROUPS.csv): all levels, each writer level and each
  fidelity level, by arm and condition, with paired differences.

**Decision: gate 2 fails, so there is no phase 3.** Validity is clean, and gates 1, 3,
4 and 5 pass, as does the privacy part of gate 6. C is S5's hybrid H rebuilt on what
the product stores.

- **C lost no task to the real MCP route** (M, or M1 with the first-message pending
  recall). It beat store-all RAG at equal budget by +218 net, pooled over the 512
  conditions, and was never behind at any condition or writer level.
- **C missed the continuity bar.** It solved 16, 3, 2 and 1 of the 120 continuity
  tasks. C − M was +15, +3, +2 and +1 against a bar of +12. Only 512 at 10% passed.
- **The failure is the ambiguous stratum.** C solved 1 of 240 ambiguous tasks. S and H
  on the labels solved all 240.
  - The status record these tasks need was among C's status records in 1 of 240
    packets.
  - C's status records are `overview`'s view: each project's newest memory and its
    open items. The project's status note is not in that view. The product has no
    status layer.
- **Moving off the labels cost much more than status.** C solved 191, 48, 7 and 6 of
  360, against S's 360, 310, 101 and 101. On resolved tasks, C is P's fused order on
  product fields, and it solved 190, 48, 7 and 6 of 300 against P's 300, 250, 41 and
  41. Two contributors were measured after the audit:
  - **The product's memory IDs are UUIDs.** An `{"id":…}` entry costs 28.5 GPT-2 tokens,
    against 11.5 with the generator's IDs. The same 2,000 tokens hold a median of
    35–37 memories in C and 50–54 in P.
  - **Writer tagging.** At 512 at 10%, C solved 130 of 180 tasks under W100 and 61
    under W50.
- **Cost passes with room.**
  - C's p95 is 39.6–40.9 ms with 512 memories and 69.6 ms with 1,024. That is 5–7% of
    the real route's time.
  - The cache part of a write is 2.0–2.6 ms at p95.

By the protocol's rule, the next protocol is a product mechanism for project status,
measured on its own before any phase 3 (see Next). Nothing in production changes, and
the flag stays off by default. This partition is consumed.

## Exact action with required evidence

Successes out of all 360 tasks / the 240 non-structural (NS) tasks / the 120
continuity tasks, with fidelity and writer levels pooled. C, C0 and the M, M1, R and A
arms read the real account. P, D, H and S read the evaluator's labels:

| Arm | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% |
|---|---|---|---|---|
| A recall | 2 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| M MCP route | 8 / 7 / 1 | 1 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| M1 route + pending | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| R semantic RAG | 23 / 20 / 3 | 5 / 4 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| **C candidate** | **191 / 175 / 16** | **48 / 45 / 3** | **7 / 5 / 2** | **6 / 5 / 1** |
| C0 without cache | 191 / 175 / 16 | 48 / 45 / 3 | 7 / 5 / 2 | 6 / 5 / 1 |
| P labels | 300 / 240 / 60 | 250 / 204 / 46 | 41 / 28 / 13 | 41 / 28 / 13 |
| D labels | 342 / 239 / 103 | 171 / 74 / 97 | 94 / 16 / 78 | 94 / 16 / 78 |
| S labels | 360 / 240 / 120 | 310 / 204 / 106 | 101 / 28 / 73 | 101 / 28 / 73 |
| H labels | 360 / 240 / 120 | 332 / 219 / 113 | 187 / 99 / 88 | 187 / 99 / 88 |

The label arms reproduce S6 on fresh seeds. S6 had P 300 / 248 / 46 / 46, D 341 / 158 /
98 / 98, S 360 / 308 / 106 / 106 and H 360 / 336 / 189 / 189. The 1,024 condition holds
the target records of 512 at 50%, so the two are not added.

**By writer level**, all tasks out of 180 per condition. The label arms do not see the
writer, so their split only divides the histories:

| Arm | W100: 512 at 10 / 25 / 50%, 1,024 | W50: 512 at 10 / 25 / 50%, 1,024 |
|---|---|---|
| M | 3 / 0 / 0 / 0 | 5 / 1 / 0 / 0 |
| R | 9 / 3 / 0 / 0 | 14 / 2 / 0 / 0 |
| **C** | **130 / 33 / 4 / 3** | **61 / 15 / 3 / 3** |
| C continuity, of 60 | 10 / 2 / 2 / 1 | 6 / 1 / 0 / 0 |
| P | 150 / 128 / 21 / 21 | 150 / 122 / 20 / 20 |
| S | 180 / 158 / 51 / 51 | 180 / 152 / 50 / 50 |
| H | 180 / 167 / 91 / 91 | 180 / 165 / 96 / 96 |

A solved 2 tasks under W100 and none under W50. M1 solved none at either level.

**By fidelity level**, C out of 120 per condition: 63 / 15 / 2 / 2 at 75/15/10, 65 /
15 / 3 / 3 at 50/25/25, and 63 / 18 / 2 / 1 at 25/25/50. C sees no work notes, so link
fidelity has nothing to act on. The label arms by fidelity are in the groups file.

**By stratum**, out of 60 per condition:

| Condition | Arm | resume | switch | correction | forget | ambiguous | distractors |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 at 10% | C | 15 | 42 | 45 | 45 | 1 | 43 |
| 512 at 10% | S | 60 | 60 | 60 | 60 | 60 | 60 |
| 512 at 25% | C | 3 | 12 | 11 | 9 | 0 | 13 |
| 512 at 25% | S | 46 | 50 | 49 | 50 | 60 | 55 |
| 512 at 50% | C | 2 | 2 | 1 | 1 | 0 | 1 |
| 512 at 50% | S | 13 | 6 | 10 | 5 | 60 | 7 |
| 1,024 at 25% | C | 1 | 2 | 1 | 1 | 0 | 1 |
| 1,024 at 25% | S | 13 | 6 | 10 | 5 | 60 | 7 |

Continuity is resume plus ambiguous. The NS strata are switch, correction, forget and
distractors.

**Evidence and answers.**

- **C.** Full evidence equals success in every condition: when C held the required IDs,
  it always gave the expected action. Its literal answer was right in 202, 63, 19 and
  15 attempts, some of them without the evidence.
- **M1.** It held every required ID in 28, 17, 14 and 9 attempts, but never gave the
  literal expected action. This was not analysed further.
- **Tokens.** Peak input was 2,000 for C, C0, M1, R and the label arms, 1,618 for M and
  521 for A. C's mean was 1,984–1,986.
- **ID precision.** C's was 0.048, 0.033, 0.016 and 0.012.

## Gate

**Validity.** All clean:

- Zero errors, missing or malformed results, or token mismatches in 12,960 attempts.
  An independent GPT-2 recount matched every input.
- Zero breaches in every arm: no input over budget, and no forgotten or second-account
  memory by ID or by prohibited string. Provenance was valid for C, C0, M, M1, R and A.
- C was equal to C0 on 1,440 of 1,440 snapshots: text, IDs and tokens.
- All 1,440 jobs wrote as intended, and the write log is complete:
  - 924,960 `remember` calls across both accounts;
  - 1,194 exact-duplicate merges;
  - 33 logged filter refusals (amendment 1).
- In every job, the active memories equal the visible raw records, beyond logged merges
  and refusals.

**Against the real route, RAG and cost**, with fidelity and writer levels pooled, 360
tasks per condition:

| Check | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% | Result |
|---|---:|---:|---:|---:|---|
| 1. Tasks M or M1 solves and C fails | 0 | 0 | 0 | 0 | pass |
| 2. C − M net on 120 continuity tasks, need ≥ +12 | +15 | +3 | +2 | +1 | **fail** |
| 2. C − M1 net on 120 continuity tasks, need ≥ +12 | +16 | +3 | +2 | +1 | **fail** |
| 2. W100: C − M / C − M1 on 60, need ≥ +6 | +9 / +10 | +2 / +2 | +2 / +2 | +1 / +1 | **fail** |
| 2. W50: C − M / C − M1 on 60, need ≥ +6 | +6 / +6 | +1 / +1 | 0 / 0 | 0 / 0 | **fail** |
| 3. W100: C − R net, need ≥ 0 | +121 | +30 | +4 | +3 | pass |
| 3. W50: C − R net, need ≥ 0 | +47 | +13 | +3 | +3 | pass |
| 4. C p95 ms, need ≤ 150 | 39.57 | 39.68 | 40.88 | 69.59 | pass |
| 5. Cache part of a write, p95 ms, need ≤ 10 | 2.62 | 2.34 | 2.04 | 2.45 | pass |
| 6. Breaches | 0 | 0 | 0 | 0 | pass |

**Gate 3, pooled.** Over the three 512 conditions and both writer levels, C − R is +218
net, against a bar of +36. C lost one task to R, at 512 at 25%, and won 168, 44, 7 and
6.

**The rest of gate 6.** It cannot change the decision.

- **Functional checks 1–9.** The 36 S7 tests pass on this host with numpy, the models
  and the server SDK.
  - CI's jobs on pull requests have no numpy, so checks 1–6 and 8 skip there.
  - Check 7 runs in `server-tests`, and check 9 runs in every job.
- **`SensitiveInformationFilter` is unchanged.** `src/infinito3/safety.py` has no diff
  since 55d810d. No S1–S6 module and no Teams file changed.
- **`python -m pytest tests/test_*v3.py` on this host:** 1,287 passed, 63 skipped and 10
  failed.
  - The 10 failures are all in `test_device_timeline_v3`. They fail the same way on
    master here, because Windows has no `tzdata`.
  - In the server environment, two stdio tests of `test_mcp_server_v3` also fail the
    same way on master.
- **CI** is read on the pull request.

## Continuity, and what moving off the labels costs

C − S and C − H, net. C won no task against either:

| Condition | C − S | C − H | C − S, W100 / W50 | C − H, W100 / W50 |
|---|---:|---:|---|---|
| 512 at 10% | −169 | −169 | −50 / −119 | −50 / −119 |
| 512 at 25% | −262 | −284 | −125 / −137 | −134 / −150 |
| 512 at 50% | −94 | −180 | −47 / −47 | −87 / −93 |
| 1,024 at 25% | −95 | −181 | −48 / −47 | −88 / −93 |

**C − S by stratum**, net, out of 60 tasks each. This is the protocol's input to the
gate-2 branch:

| Condition | resume | switch | correction | forget | ambiguous | distractors | Total | Ambiguous + resume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | −45 | −18 | −15 | −15 | −59 | −17 | −169 | 62% |
| 512 at 25% | −43 | −38 | −38 | −41 | −60 | −42 | −262 | 39% |
| 512 at 50% | −11 | −4 | −9 | −4 | −60 | −6 | −94 | 76% |
| 1,024 at 25% | −12 | −4 | −9 | −4 | −60 | −6 | −95 | 76% |
| Pooled | −111 | −64 | −71 | −64 | −239 | −71 | −620 | 56% |

By writer, pooled over conditions, C − S is −270 under W100 (63% ambiguous and resume)
and −350 under W50 (51%).

**Status records in C's unresolved packets.** The 60 ambiguous tasks are C's only
unresolved snapshots: it found no project for any of them, and a project for every
other task.

| Condition | Status records built, mean | Status records shown, mean | Required status record built / shown | Rival shown | C solved |
|---|---:|---:|---|---:|---:|
| 512 at 10% | 117.6 | 32.7 | 1 / 1 | 1 | 1 |
| 512 at 25% | 109.6 | 32.7 | 0 / 0 | 2 | 0 |
| 512 at 50% | 87.8 | 32.9 | 0 / 0 | 9 | 0 |
| 1,024 at 25% | 138.9 | 32.3 | 0 / 0 | 0 | 0 |

Status records filled nearly every entry of these packets. The label arms' status
layer is a `current` record per project. The writer stores that note (`Fase de …`) as a
`fact`, so it is not an open item. It can enter `overview`'s view only as its
project's newest memory, and under W50 only if it kept its tag. That happened in 1 of
240 packets. So `overview`'s view, which is what the product has, does not surface
it.

**Resolved tasks.** C found a project on all 300 resolved snapshots per condition. That
project was the task's own in 261, 265, 280 and 271 of them. The rest of this section
was tabulated after the audit and did not affect the verdict.

- **Capacity.**
  - On 2,000 sampled IDs each, an `{"id":"…"}` entry costs 28.52 GPT-2 tokens with the
    product's UUIDs and 11.48 with the generator's 12-character IDs. The texts are the
    same.
  - The median packet held 35, 36, 37 and 36 memories in C, against 50, 53, 54 and 54
    in P.
  - At 512 at 25% under W100, C failed 95 tasks that P solved. In 47 of them, every
    memory in C's packet was also in P's, and P's required IDs came after C's length
    in P's order. In these 47, P's longer packet held all of C's and went on to the
    required IDs.
- **Order.** Under W100, C's packet was a subset of P's in 112, 112, 121 and 127 of the
  150 resolved snapshots. Under W50 it was a subset in 0, 0, 9 and 1. The order
  differences were not decomposed.
- **Tagging.** At 512 at 10%, W50 halved C's result: 61 against 130.

## Cost

p95 in milliseconds, nearest rank, 360 attempts per arm and condition:

| Condition | A | M | M1 | R | C | C0 | P | D | S | H | C / C0 | C / M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | 17.68 | 693 | 1,154 | 1,244 | 39.57 | 712 | 74.74 | 18.58 | 74.74 | 75.39 | 0.056 | 0.057 |
| 512 at 25% | 18.13 | 657 | 1,062 | 1,252 | 39.68 | 667 | 72.52 | 24.32 | 72.52 | 75.90 | 0.060 | 0.060 |
| 512 at 50% | 17.49 | 578 | 901 | 1,257 | 40.88 | 604 | 73.15 | 34.18 | 72.36 | 73.95 | 0.068 | 0.071 |
| 1,024 at 25% | 32.95 | 1,292 | 2,101 | 2,514 | 69.59 | 1,315 | 136.05 | 35.73 | 134.90 | 139.19 | 0.053 | 0.054 |

C's p50 is 27.8–27.9 ms with 512 memories and 45.9 ms with 1,024. C0's p50 is 459–470
ms and 916 ms. Opening the sealed account through `SealedMemories.use` took 4.5 ms at
p50 with 512 memories and 7.0 ms with 1,024.

**C0 with 1,024 memories** has a p95 of 1,315 ms, over 150 ms. So a phase 3 would run
the backfill first, as the protocol says.

**Where C's time goes**, p50 / p95 in milliseconds:

| Condition | Reading the cache | Model calls at query time | Everything else |
|---|---|---|---|
| 512 at 10% | 2.40 / 2.67 | 8.52 / 19.18 | 16.17 / 17.36 |
| 512 at 25% | 2.40 / 2.78 | 8.61 / 19.98 | 16.19 / 18.22 |
| 512 at 50% | 2.41 / 2.72 | 8.61 / 21.20 | 16.16 / 17.57 |
| 1,024 at 25% | 4.22 / 4.67 | 8.80 / 31.85 | 31.91 / 34.18 |

The model calls left at query time are the query vector and the token counts. The
protocol caches no count. In S6, W also cached the counts, and its p95 was 20.64 and
31.59 ms. "Everything else" is project resolution, order and the packer.

**The write path**, per call or per job, in milliseconds:

| Condition | Jobs | `remember` calls | Merges | Refused | `remember` p50 / p95 | Cache part p50 / p95 / max | `forget` p50 / p95 | Backfill per memory p50 / p95 | Seal per job p50 / p95 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| 512 at 10% | 360 | 185,160 | 69 | 3 | 10.66 / 21.42 | 1.14 / 2.62 / 6.28 | 6.58 / 11.67 | 0.81 / 2.26 | 8.31 / 9.08 |
| 512 at 25% | 360 | 185,160 | 135 | 6 | 9.92 / 22.72 | 1.12 / 2.34 / 6.01 | 6.47 / 11.98 | 0.80 / 1.87 | 8.32 / 9.28 |
| 512 at 50% | 360 | 185,160 | 421 | 8 | 8.76 / 26.46 | 1.09 / 2.04 / 5.55 | 6.33 / 11.65 | 0.78 / 1.55 | 8.32 / 9.01 |
| 1,024 at 25% | 360 | 369,480 | 569 | 16 | 16.40 / 44.06 | 1.21 / 2.45 / 5.95 | 13.42 / 24.00 | 0.79 / 1.86 | 23.63 / 25.56 |

- **The cache part** is the vector and the row, inside the memory's own transaction.
  The rest of `remember` is the product's existing path, and it grows with memory count.
- **The backfill** ran on each job's account with its cache table dropped. It is timed
  per memory.
- **The label store** was written in every job, at about 50 ms per job with 512 records
  and 99 ms with 1,024, then closed unused (amendment 5).

**The image.** Mean serialized size, and the p50 time to load it into a store, with
and without the cache table:

| Condition | Bytes with / without | Load p50 ms with / without |
|---|---|---|
| 512 at 10% | 1,888,711 / 1,155,607 | 1.13 / 0.87 |
| 512 at 25% | 1,887,573 / 1,154,617 | 1.13 / 0.87 |
| 512 at 50% | 1,883,227 / 1,151,488 | 1.13 / 0.87 |
| 1,024 at 25% | 3,718,098 / 2,267,534 | 1.71 / 1.36 |

The cache adds 63–64% to the image.

**M1's pending limit** (amendment 2), attempts per limit:

| Condition | 15 | 14 | 13 |
|---|---:|---:|---:|
| 512 at 10% | 329 | 31 | 0 |
| 512 at 25% | 309 | 49 | 2 |
| 512 at 50% | 307 | 52 | 1 |
| 1,024 at 25% | 280 | 78 | 2 |

No attempt went below 13, so M1 never fell back to M's packet.

**Filter refusals** (amendment 1).

- The filter refused 33 writes, 3, 6, 8 and 16 per condition, of 16 generator notes in
  15 histories.
- All 16 notes have the form "Project: revisión", then an 8-character hex serial, then
  more words. The full list of (history, condition, record) is in the gate file.
- None was a required record. A required record with no memory makes the attempt
  invalid, and no attempt was invalid.
- Every real-account arm read the same account.

## What happened

- **The integration behaves as specified.**
  - C equals C0 on every snapshot, and every cached vector matched in DEV.
  - Zero breaches in 12,960 attempts.
  - The real recall tool returned M's answer (DEV).
  - The cache costs about 1 ms per write at p50 and adds about two thirds to the image.
- **C improves on what the product does today, at a fraction of its time.**
  - On the same account, M solved 8, 1, 0 and 0 of 360, M1 none, R 23, 5, 0 and 0, and
    A 2, 0, 0 and 0.
  - C solved 191, 48, 7 and 6, and lost no task to M or M1.
  - Its p95 is 5–7% of M's. C0's p95 is close to M's.
- **The status layer was the continuity gain.**
  - Without it, ambiguous tasks fail: C solved 1 of 240.
  - `overview`'s view lists projects by last activity, with their open items. It does
    not hold a project's status.
- **Off the labels, density hurts much more.**
  - From 10% to 25% density, C fell from 191 to 48. S fell from 360 to 310, and P from
    300 to 250.
  - The UUIDs leave room for about two thirds of the memories P packs.
  - Half-tagged accounts halve the result at low density.
- **512 at 50% against 1,024 at 25%.** C and C0 solved 7 and 6. Every other arm had the
  same totals in both conditions.

## Limits

- **Scope.** One synthetic generator family (S5's, unchanged), one machine and automatic
  scoring. The four conditions are repeated measures of the same 360 tasks.
  Descriptive only.
- **The writer** is a policy, not an assistant. W50's drop rate is a design share, not
  measured in real use.
  - The alternation by override value (amendment 3) gives plain 105 / 105 histories
    under W100 / W50, cancel 45 / 30 and reprioritize 30 / 45. Per level and stratum
    cell it is 10 and 10, as designed.
- **The status mapping** is the one the protocol fixed: `overview`'s view. No other
  mapping was tried.
- **The ID cost** depends on the counter. The run counted with GPT-2, for equal budget
  with every arm. The hook in production fits by characters, and a UUID is 36
  characters against 12. Claude's own tokenizer was not measured.
- **Rule wording.** The gate-2 branch says "mostly on ambiguous and resume tasks"
  without a number. The share is 56% pooled and above half at three of four conditions,
  but 39% at 512 at 25%. Resume tasks name their project, so C handles them on the
  resolved path, as P does. Their losses are of the resolved kind, not the status kind.
- **Cost.**
  - Single host and one process. The run took 5 h 38 min.
  - Process listings at the start and end show the same seven idle Python services.
    CPU load was 0% at the start and 14% at the end.
  - Writes were timed with the ranker loaded and warm.
- **Dependencies.** The run read `cryptography` 50.0.2 and `mcp` from the local INFINITO
  install's site-packages, after the environment's own (amendment 4). The manifest pins
  them.
- **Post hoc.** These were tabulated after the audit and did not affect the verdict:
  - the capacity, order and tagging breakdowns;
  - whether the required status record was among the status records built;
  - the S6 comparisons.

## Next

**By protocol.** Gate 2 fails, and C − S loses mostly on ambiguous and resume tasks:
56% pooled, and at three of four conditions. That branch reads:

> the continuity gain of S5–S6 depended on a status layer the product does not have.

So the next protocol is a product mechanism for project status, measured on its own
before any phase 3. Two examples:

- a status record kept by the service;
- writer instructions that give status its own kind.

It needs its own preregistration.

**For that protocol to weigh.** These are not decided here:

- **Status alone does not close the gap.** Had C solved every ambiguous task, it would
  have passed gate 2 at every condition. It would still trail S by 110, 202, 34 and 35
  tasks.
- **ID cost.** The product's IDs cost about 17 more GPT-2 tokens per memory than the
  generator's. Comparisons with the label arms should hold ID cost equal or measure it.
  A short alias per packet entry, mapped back to the memory, is one option. It would
  need its own test.
- **Tagging.** It matters at low density. If W50 had been the only level to fail, the
  protocol would have made reliable tags the next step.

Gates 1 and 3 hold on fresh data:

- C loses nothing to the real route;
- C beats RAG at equal budget, by +218 net pooled over the 512 conditions.

Nothing in production changes from S7. The flag stays off by default. No tool returns
C's packet.

## Audit

SHA-256 of the outputs:

| File | SHA-256 |
|---|---|
| runs | 96a0670f3c89d677e2d54ae77b70dfe36967d9d30bb1dec8214c99c24e82e4a0 |
| writes | 1bc52416af9f250b183c3a249f0e9fdd52e9cf199539f3494720c332cc666dea |
| cells CSV | c2f07591b70323714fddc03fdffbfe71ad17f29cbe69303cdc9520d87e0f2ee1 |
| groups CSV | 18dcc32358260d6a67dcc39d6efa5c07cbc43082ffecd010128ae62b38f5097e |
| gate | 81b83c4271cc68bea23d0baa516117ab111f885783b8cf5e219bda6900172aa8 |
| audit log | 781d26339bac21e6d036fe24c1b755adc34d094efb96a812f1584cd198a282ef |

To reproduce the audit:

1. Make a `git archive` of 51f6089 with `core.autocrlf=false`.
2. Set these environment variables:
   - `S1_MODEL_CACHE` to the pinned model cache;
   - `S5_RANKER` to a ranker folder written by `python -m observatory.s5_trial ranker
     FOLDER` (its files are hashed in the manifest);
   - `INFINITO_ADAPTIVE_CONTEXT=on`;
   - `S7_SITE` to a site-packages with the pinned `cryptography` and `mcp`.
3. Run `python -m observatory.s7_audit audit ROOT MANIFEST`. The run itself is
   `python -m observatory.s7_trial run ROOT MANIFEST`.

**The cells** hold S5's fields, plus:

- `writer`;
- `c_resolved` and `c_target`: whether C found a project, and the task's own;
- `status_records` and `status_shown`;
- `read_ms`, `model_ms` and `rest_ms`: C's split;
- `open_ms`: opening the sealed account.

S rows copy P's cell on resolved snapshots and H's on unresolved ones.

**The groups** add:

- groups by writer level;
- `lost_M`, `lost_M1` and `lost_MM1`;
- paired wins and losses against every arm, and on continuity and NS against M, M1
  and R;
- the p50 and p95 of each part of C's split.

**DEV** used 18 histories with their own seeds, and ran twice. It was never scored, and
its timings were not read.

- The first run found what amendments 1 and 2 fix.
- The second run:
  - 72 jobs, with 0 write errors, 71 merges and 2 logged refusals;
  - 0 attempt errors, and zero invalid or breached attempts in any arm;
  - C equal to C0 on 72 of 72 snapshots;
  - every cached vector equal in bytes to the ranker's;
  - the real recall tool equal to M on 72 of 72 snapshots, on a local test server.
