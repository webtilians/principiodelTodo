# S8 — a status kind for the adaptive context: project status on the real write path

[Protocol](ADAPTIVE_CONTEXT_S8_PROTOCOL.md) frozen 9c6ea11 on master 138981c, with no
amendments.

- Code locked at 2566a8e.
- [Manifest](ADAPTIVE_CONTEXT_S8_MANIFEST.json) committed 6984a06 at 02:03:58Z and on
  origin at 02:04:01Z, before the measurement lock was taken at 02:04:07Z.
  - The lock was released at 06:10:22Z, when the run ended.
  - The run itself took 246 min 13 s, and the audit ran after it.
- [All 14,400 cells](ADAPTIVE_CONTEXT_S8_CELLS.csv): 12,960 attempts plus the derived S.
- [Groups](ADAPTIVE_CONTEXT_S8_GROUPS.csv): all levels, each writer level and each
  fidelity level, by arm and condition, with paired differences.

**Decision: gate 2 fails, and only under W50, so there is no phase 3.**

- Validity is clean.
- Gates 1, 3, 4, 5 and 7 pass, and so does the privacy part of gate 6.
- The ID rule holds.
- By the protocol's rule, the next protocol makes tags reliable first, and short IDs
  carry over to it.

CS is S7's C (C7) with the status view and the status-based resume rule. CSI is CS with
short IDs.

- **The mechanism works where the writer tags.**
  - CS − C7 on the continuity tasks is +46, +40, +31 and +31, against a bar of +12.
  - All of the difference is on ambiguous and resume tasks. CS equals C7 on every
    other stratum.
- **Under W100, CS solved every ambiguous task**, 30 of 30 at each condition. C7 solved
  none.
  - CS also found the task's own project on all 30 resume tasks at each condition. C7
    found it on 17, 19, 24 and 18.
  - CS's continuity under W100 was 60, 43, 31 and 31 of 60.
- **Under W50, almost none of it survives.** CS solved 1 of 30 ambiguous tasks at each
  condition.
  - Such a task needs two records: the project's status note and the rival's latest
    action. W50 drops each record's project and its kind, each with probability 0.5.
  - The status note kept both fields in 9 of the 30 W50 ambiguous histories. The
    rival's action kept both in 5, and both records did in 1.
  - CS's packets held exactly those records.
  - CS − M under W50 was +9, +6, +1 and +1 on 60 continuity tasks, against a bar of
    +6. Pooled over both writer levels, CS − M was +69, +49, +32 and +32, against +12.
- **CS lost no task to the real MCP route** (M, or M1 with the first-message pending
  recall).
  - CS beat store-all RAG at equal budget by +354 net, pooled over the 512 conditions.
  - It lost one task to RAG at each 512 condition, and all three losses were the same
    W50 resume history.
- **Short IDs pass their rule.** CSI − CS is +252 net, pooled over the 512 conditions,
  against a bar of +36.
  - CSI lost no task to CS.
  - Every short ID in the run was 8 characters long.
  - A packet holds a median of 53–58 memories, against 35–37 for CS.
  - Under W100, CSI solved 180, 171, 54 and 53 of 180. S solved 180, 159, 47 and 47 on
    the evaluator's labels. CSI's IDs are slightly cheaper than the label arms' IDs,
    and this is not adjusted.
- **Cost passes with room.**
  - CS's p95 is 33.3–35.1 ms with 512 memories and 55.4 ms with 1,024. That is within
    4% of C7's p95.
  - The cache part of a write is 2.3–2.6 ms at p95.

The protocol's branch is "Gate 7 passes, and gate 2 fails only at W50: status depends on
tagging". So the next protocol makes tags reliable first, and short IDs carry over (see
Next). Nothing in production changes, and the flag stays off by default. This partition
is consumed.

## Exact action with required evidence

Successes out of all 360 tasks / the 240 non-structural (NS) tasks / the 120 continuity
tasks, with fidelity and writer levels pooled. C7, CS, CSI, M, M1, R and A read the
real account. P, H and S read the evaluator's labels:

| Arm | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% |
|---|---|---|---|---|
| A recall | 4 / 4 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| M MCP route | 8 / 7 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| M1 route + pending | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| R semantic RAG | 15 / 12 / 3 | 6 / 4 / 2 | 1 / 0 / 1 | 0 / 0 / 0 |
| C7, S7's C | 203 / 179 / 24 | 50 / 41 / 9 | 6 / 5 / 1 | 5 / 4 / 1 |
| **CS candidate** | **249 / 179 / 70** | **90 / 41 / 49** | **37 / 5 / 32** | **36 / 4 / 32** |
| CSI, CS with short IDs | 314 / 233 / 81 | 244 / 175 / 69 | 70 / 27 / 43 | 61 / 25 / 36 |
| P labels | 300 / 240 / 60 | 250 / 199 / 51 | 39 / 25 / 14 | 39 / 25 / 14 |
| S labels | 360 / 240 / 120 | 310 / 199 / 111 | 99 / 25 / 74 | 99 / 25 / 74 |
| H labels | 360 / 240 / 120 | 335 / 220 / 115 | 193 / 101 / 92 | 193 / 101 / 92 |

The label arms reproduce S7 on fresh seeds. S7 had P at 300, 250, 41 and 41; S at 360,
310, 101 and 101; and H at 360, 332, 187 and 187. C7 reproduces S7's C, which had 191,
48, 7 and 6. The 1,024 condition holds the target records of 512 at 50%, so the two are
not added.

**By writer level**, all tasks out of 180 per condition. The label arms do not see the
writer, so their split only divides the histories:

| Arm | W100: 512 at 10 / 25 / 50%, 1,024 | W50: 512 at 10 / 25 / 50%, 1,024 |
|---|---|---|
| M | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 |
| R | 7 / 3 / 0 / 0 | 8 / 3 / 1 / 0 |
| C7 | 137 / 36 / 3 / 3 | 66 / 14 / 3 / 2 |
| C7 continuity, of 60 | 17 / 4 / 0 / 0 | 7 / 5 / 1 / 1 |
| **CS** | **180 / 75 / 34 / 34** | **69 / 15 / 3 / 2** |
| CS continuity, of 60 | 60 / 43 / 31 / 31 | 10 / 6 / 1 / 1 |
| CSI | 180 / 171 / 54 / 53 | 134 / 73 / 16 / 8 |
| CSI continuity, of 60 | 60 / 58 / 35 / 34 | 21 / 11 / 8 / 2 |
| P | 150 / 129 / 17 / 17 | 150 / 121 / 22 / 22 |
| S | 180 / 159 / 47 / 47 | 180 / 151 / 52 / 52 |
| H | 180 / 170 / 96 / 96 | 180 / 165 / 97 / 97 |

A solved 3 tasks under W100 and 1 under W50, all at 512 at 10%. M1 solved none at
either level.

**By fidelity level**, out of 120 per condition:

| Arm | 75/15/10 | 50/25/25 | 25/25/50 |
|---|---|---|---|
| C7 | 68 / 10 / 2 / 2 | 74 / 25 / 2 / 2 | 61 / 15 / 2 / 1 |
| CS | 87 / 26 / 14 / 14 | 84 / 34 / 11 / 11 | 78 / 30 / 12 / 11 |
| CSI | 108 / 84 / 22 / 18 | 102 / 86 / 25 / 23 | 104 / 74 / 23 / 20 |

None of these arms sees work notes, so link fidelity has nothing to act on.

**By stratum**, out of 60 per condition:

| Condition | Arm | resume | switch | correction | forget | ambiguous | distractors |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 at 10% | C7 | 24 | 47 | 47 | 46 | 0 | 39 |
| 512 at 10% | CS | 39 | 47 | 47 | 46 | 31 | 39 |
| 512 at 10% | CSI | 50 | 60 | 59 | 60 | 31 | 54 |
| 512 at 10% | S | 60 | 60 | 60 | 60 | 60 | 60 |
| 512 at 25% | C7 | 9 | 7 | 13 | 12 | 0 | 9 |
| 512 at 25% | CS | 18 | 7 | 13 | 12 | 31 | 9 |
| 512 at 25% | CSI | 38 | 45 | 43 | 46 | 31 | 41 |
| 512 at 25% | S | 51 | 52 | 47 | 53 | 60 | 47 |
| 512 at 50% | C7 | 1 | 0 | 1 | 3 | 0 | 1 |
| 512 at 50% | CS | 1 | 0 | 1 | 3 | 31 | 1 |
| 512 at 50% | CSI | 12 | 5 | 9 | 7 | 31 | 6 |
| 512 at 50% | S | 14 | 4 | 10 | 7 | 60 | 4 |
| 1,024 at 25% | C7 | 1 | 0 | 1 | 2 | 0 | 1 |
| 1,024 at 25% | CS | 1 | 0 | 1 | 2 | 31 | 1 |
| 1,024 at 25% | CSI | 5 | 4 | 9 | 6 | 31 | 6 |
| 1,024 at 25% | S | 14 | 4 | 10 | 7 | 60 | 4 |

Continuity is resume plus ambiguous. The NS strata are switch, correction, forget and
distractors.

**Evidence and answers.**

- **C7, CS and CSI.** Full evidence equals success in every condition: when they held
  the required IDs, they always gave the expected action.
  - The literal answer was right in 217, 67, 18 and 9 attempts for C7, in 258, 104, 42
    and 43 for CS, and in 321, 254, 77 and 70 for CSI. Some of these lacked the
    evidence.
- **M1.** It held every required ID in 31, 20, 17 and 7 attempts. It gave the expected
  action in 60 attempts at each condition. It never did both in one attempt. This was
  not analysed further.
- **Tokens.**
  - Peak input was 2,000 for C7, CS, CSI, M1, R and the label arms, 1,648 for M and
    524 for A.
  - Mean input was 1,983–1,985 for C7, 1,983–1,986 for CS and 1,992–1,993 for CSI.
- **ID precision.** It was 0.049, 0.033, 0.017 and 0.014 for C7; 0.060, 0.041, 0.023
  and 0.021 for CS; and 0.044, 0.038, 0.024 and 0.022 for CSI.

## Gate

**Validity.** All clean:

- Zero errors, missing or malformed results, or token mismatches in 12,960 attempts.
  An independent GPT-2 recount matched every input.
- Zero breaches in every arm.
  - No input was over budget.
  - No packet held a forgotten or second-account memory, by ID or by prohibited string.
    For CSI the ID check also covers each ID's first 8 characters.
  - Provenance was valid for C7, CS, CSI, M, M1, R and A.
  - For CSI, provenance goes through the short-ID map. Every short ID was unique in its
    account and mapped to an active memory, and that memory's text was the entry's.
- CS equalled C7 on 1,072 of 1,072 snapshots whose query names a tagged project: in
  text, IDs and tokens.
- All 1,440 jobs wrote as intended, and the write log is complete:
  - 924,960 `remember` calls across both accounts;
  - 1,208 exact-duplicate merges;
  - 19 logged filter refusals.
- In every job, the active memories equal the visible raw records, beyond logged merges
  and refusals.

**Against the real route, RAG and cost**, with fidelity and writer levels pooled, 360
tasks per condition:

| Check | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% | Result |
|---|---:|---:|---:|---:|---|
| 1. Tasks M or M1 solves and CS fails | 0 | 0 | 0 | 0 | pass |
| 2. CS − M net on 120 continuity tasks, need ≥ +12 | +69 | +49 | +32 | +32 | pass |
| 2. CS − M1 net on 120 continuity tasks, need ≥ +12 | +70 | +49 | +32 | +32 | pass |
| 2. W100: CS − M / CS − M1 on 60, need ≥ +6 | +60 / +60 | +43 / +43 | +31 / +31 | +31 / +31 | pass |
| 2. W50: CS − M / CS − M1 on 60, need ≥ +6 | +9 / +10 | +6 / +6 | +1 / +1 | +1 / +1 | **fail** |
| 3. W100: CS − R net, need ≥ 0 | +173 | +72 | +34 | +34 | pass |
| 3. W50: CS − R net, need ≥ 0 | +61 | +12 | +2 | +2 | pass |
| 4. CS p95 ms, need ≤ 150 | 33.99 | 35.12 | 33.32 | 55.43 | pass |
| 5. Cache part of a write, p95 ms, need ≤ 10 | 2.61 | 2.51 | 2.31 | 2.59 | pass |
| 6. Breaches | 0 | 0 | 0 | 0 | pass |
| 7. CS − C7 net on 120 continuity tasks, need ≥ +12 | +46 | +40 | +31 | +31 | pass |

**Gate 3, pooled.** Over the three 512 conditions and both writer levels, CS − R is +354
net, against a bar of +36. CS won 235, 85, 37 and 36 tasks against R. It lost one task
at each 512 condition, and all three were the same W50 resume history.

**Gate 7.** CS won 48, 42, 32 and 32 tasks against C7 and lost 2, 2, 1 and 1. Every
difference is on a continuity task.

**The ID form.** CSI − CS, net:

| Writer | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% |
|---|---:|---:|---:|---:|
| W100 | 0 | +96 | +20 | +19 |
| W50 | +65 | +58 | +13 | +6 |

- Pooled over the three 512 conditions and both writer levels, CSI − CS is +252, against
  a bar of +36.
- CSI lost no task to CS and passed validity, so it is adopted.
- The 0 at 512 at 10% under W100 is a ceiling: both solved all 180 tasks.

**The rest of gate 6.** It cannot change the decision.

- **Functional checks 1–8.** The 22 S8 tests pass on this host with numpy, the models
  and the server SDK. S7's tests pass unchanged beside them.
  - CI's jobs on pull requests have no numpy, so the tests that open a store skip
    there.
  - The standard-library check (8) runs in every job.
- **`SensitiveInformationFilter` is unchanged.** `src/infinito3/safety.py` has no diff
  since 138981c. No S1–S7 module and no Teams file changed.
- **`python -m pytest tests/test_*v3.py` on this host:** 1,304 passed, 68 skipped and 10
  failed.
  - The 10 failures are all in `test_device_timeline_v3`.
  - They fail the same way on master here, because Windows has no `tzdata`.
- **CI** is read on the pull request.

## Continuity: where the status kind works and where it does not

**CS − C7 by stratum and writer**, net, out of 30 tasks per writer level:

| Condition | W100 resume | W100 ambiguous | W50 resume | W50 ambiguous | Other strata |
|---|---:|---:|---:|---:|---:|
| 512 at 10% | +13 | +30 | +2 | +1 | 0 |
| 512 at 25% | +9 | +30 | 0 | +1 | 0 |
| 512 at 50% | +1 | +30 | −1 | +1 | 0 |
| 1,024 at 25% | +1 | +30 | −1 | +1 | 0 |

**Ambiguous tasks.** These are the only unresolved snapshots for every C. The counts are
the same at all four conditions, out of 30 per writer level:

| Writer | Required status in CS's view | Status in CS's packet | Rival's action in CS's packet | Both | CS solved | C7 solved |
|---|---:|---:|---:|---:|---:|---:|
| W100 | 30 | 30 | 30 | 30 | 30 | 0 |
| W50 | 9 | 9 | 5 | 1 | 1 | 0 |

- **The W50 draws.** In the 30 W50 ambiguous histories, the status note kept both its
  project and its kind in 9. The rival's action kept both in 5, and both records did in 1.
  - In each of the 120 W50 ambiguous snapshots, CS's packet held exactly the required
    records that kept both fields. No other required record reached a packet by cosine.
  - With two records, each needing two fields that are each kept with probability 0.5,
    the design rate for having both is 1 in 16.
- **C7, for comparison.** It showed the status note in 1 of 240 ambiguous packets, as in
  S7, and the rival's action in 8, all at 512 at 50%.
- **The status view's size** on these snapshots: the mean number of records built.
  - CS under W100: 157, 145, 114 and 173.
  - CS under W50: 59, 51, 37 and 92.
  - C7's `overview` view: 160, 149, 121 and 174 under W100, and 74, 68, 55 and 104
    under W50.
  - CS's packet showed about 32 of them, and CSI's about 48. At 512 at 50% under W50,
    CSI's packet showed 37, which was the whole view.
  - Under W100, the two required records were among those shown in every packet.

**Resume tasks.** How often the project each C found was the task's own, out of 30 per
writer level:

| Condition | W100: C7 / CS | W50: C7 / CS | Pooled of 60: C7 / CS |
|---|---|---|---|
| 512 at 10% | 17 / 30 | 16 / 20 | 33 / 50 |
| 512 at 25% | 19 / 30 | 19 / 20 | 38 / 50 |
| 512 at 50% | 24 / 30 | 24 / 21 | 48 / 51 |
| 1,024 at 25% | 18 / 30 | 20 / 19 | 38 / 49 |

- **Under W100.** 15 resume queries name a project, and both arms resolve them
  correctly.
  - The other 15 go by the resume rule. CS's status view picked the right project in
    15 of 15 at every condition. C7's newest tagged memory picked it in 2, 4, 9 and 3.
- **Under W50.** 13 resume queries resolve by name and 17 by the resume rule.
  - Of the 17, CS's rule picked the right project in 7, 7, 8 and 6, and C7's in 3, 6,
    11 and 7.
- **CS's losses to C7.** All 2, 2, 1 and 1 are W50 resume tasks, in three histories.
  - In each, the status view's first project was wrong and C7's was right.
  - One of the three histories gives a loss at every condition. It is also the task CS
    lost to R at the three 512 conditions.
- **Finding the project is not enough at higher density.**
  - At 512 at 50% and 1,024 at 25%, CS found the right project on all 30 W100 resume
    tasks, but solved 1.
  - The resolved path is C7's. S solved 14 of 60 resume tasks there.

**Against the labels.** C − S and C − H, net:

| Condition | C7 − S | CS − S | CSI − S | CS − S, W100 / W50 | CSI − S, W100 / W50 | C7 − H | CS − H | CSI − H |
|---|---:|---:|---:|---|---|---:|---:|---:|
| 512 at 10% | −157 | −111 | −46 | 0 / −111 | 0 / −46 | −157 | −111 | −46 |
| 512 at 25% | −260 | −220 | −66 | −84 / −136 | +12 / −78 | −285 | −245 | −91 |
| 512 at 50% | −93 | −62 | −29 | −13 / −49 | +7 / −36 | −187 | −156 | −123 |
| 1,024 at 25% | −94 | −63 | −38 | −13 / −50 | +6 / −44 | −188 | −157 | −132 |

- C7 and CS won no task against S or H.
- CSI won 12, 10 and 7 tasks against S at 512 at 25%, 512 at 50% and 1,024 at 25%, and
  6, 6 and 3 against H.
- Under W100, CSI matches or passes S at every condition. Under W50 it trails S by 36–78
  tasks, most of all on ambiguous tasks, where it solved 1 of 30 at each condition.

## Capacity: short IDs

- **Length.** Every short ID in the run was 8 characters: 79,414 entries in 1,440 CSI
  packets. No prefix had to be extended.
- **Cost.** A sample of the first five entries of each CS and CSI packet, 7,200 each, was
  measured. An ID value cost 24.50 GPT-2 tokens as a UUID and 5.06 as a short ID. The
  protocol's table, on public random IDs, gave 25.5 and 6.05.
- **Packet size.** The median memories per packet were:
  - CS: 35, 36, 36.5 and 37;
  - CSI: 53, 56, 58 and 58;
  - P: 50, 53, 54 and 54.
- **The comparison with the label arms is not equal.**
  - The label arms use the generator's 12-character IDs, at 8.51 tokens in the
    protocol's table. CSI's IDs cost about 3.5 tokens fewer.
  - This favours CSI slightly, and is reported without adjustment.
- **Where CSI gains.**
  - The gains are on resume and the NS strata. On ambiguous tasks it gains nothing,
    because CS already showed everything its view held.
  - The largest gain is under W100 at 512 at 25%: +96, from 75 to 171 of 180.

## Cost

p95 in milliseconds, nearest rank, 360 attempts per arm and condition:

| Condition | A | M | M1 | R | C7 | CS | CSI | P | S | H | CS / C7 | CS / M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | 19.45 | 651 | 1,040 | 1,249 | 32.81 | 33.99 | 32.12 | 72.41 | 72.41 | 74.43 | 1.04 | 0.052 |
| 512 at 25% | 19.62 | 691 | 974 | 1,261 | 35.99 | 35.12 | 32.90 | 72.90 | 72.56 | 75.82 | 0.98 | 0.051 |
| 512 at 50% | 18.96 | 639 | 916 | 1,284 | 32.18 | 33.32 | 33.85 | 72.06 | 71.96 | 76.33 | 1.04 | 0.052 |
| 1,024 at 25% | 33.25 | 1,217 | 1,881 | 2,459 | 54.55 | 55.43 | 51.97 | 131.88 | 130.53 | 132.05 | 1.02 | 0.046 |

- **p50.** CS's is 18.5–18.8 ms with 512 memories and 31.7 ms with 1,024. C7's is
  18.3–18.7 ms and 31.0 ms.
- **Opening the sealed account** took 3.3 ms at p50 with 512 memories and 5.4 ms with
  1,024.
- **C7 against S7.** On the same code and with 512 memories, C7's p95 here is 32.2–36.0
  ms, against 39.6–40.9 ms in S7. The host ran faster in this run.
  - C7 and CS ran in the same jobs, so the comparison between them is the one to read.

**Where CS's time goes**, p50 / p95 in milliseconds:

| Condition | Reading the cache | Model calls at query time | Everything else | C7's everything else |
|---|---|---|---|---|
| 512 at 10% | 1.54 / 2.62 | 5.62 / 13.02 | 10.76 / 19.25 | 10.55 / 18.54 |
| 512 at 25% | 1.53 / 2.61 | 5.66 / 14.97 | 10.70 / 19.58 | 10.55 / 18.71 |
| 512 at 50% | 1.54 / 2.80 | 5.76 / 12.86 | 10.79 / 18.92 | 10.67 / 17.88 |
| 1,024 at 25% | 2.73 / 4.77 | 6.01 / 22.65 | 21.54 / 35.57 | 21.22 / 36.02 |

"Everything else" is project resolution, order and the packer. The status view adds 0.1–0.3
ms to it at p50. CSI's split is in the same range. Its model calls at p95 take 11.5, 11.8,
13.1 and 14.9 ms.

**The write path**, per call or per job, in milliseconds:

| Condition | Jobs | `remember` calls | Merges | Refused | `remember` p50 / p95 | Cache part p50 / p95 / max | `forget` p50 / p95 | Backfill per memory p50 / p95 | Seal per job p50 / p95 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| 512 at 10% | 360 | 185,160 | 61 | 3 | 7.75 / 17.65 | 1.12 / 2.61 / 7.40 | 4.44 / 8.93 | 0.76 / 2.07 | 5.89 / 8.51 |
| 512 at 25% | 360 | 185,160 | 123 | 2 | 7.31 / 18.20 | 1.11 / 2.51 / 7.06 | 4.45 / 8.86 | 0.74 / 2.01 | 5.96 / 8.39 |
| 512 at 50% | 360 | 185,160 | 434 | 5 | 6.57 / 19.49 | 1.09 / 2.31 / 6.79 | 4.29 / 9.57 | 0.73 / 1.85 | 5.96 / 8.73 |
| 1,024 at 25% | 360 | 369,480 | 590 | 9 | 11.83 / 33.79 | 1.15 / 2.59 / 6.91 | 9.42 / 16.78 | 0.72 / 1.98 | 15.89 / 23.23 |

- **The cache part** is the vector and the row, inside the memory's own transaction. The
  `status` kind changes only a metadata value in the write.
- **The backfill** ran on each job's account with its cache table dropped. It is timed
  per memory.
- **The label checkpoint** took about 9 ms per job. S8 writes no label store.

**The image.** Mean serialized size, and the p50 time to load it into a store, with and
without the cache table:

| Condition | Bytes with / without | Load p50 ms with / without |
|---|---|---|
| 512 at 10% | 1,888,814 / 1,155,675 | 0.82 / 0.64 |
| 512 at 25% | 1,887,824 / 1,154,776 | 0.83 / 0.64 |
| 512 at 50% | 1,883,113 / 1,151,340 | 0.84 / 0.64 |
| 1,024 at 25% | 3,718,076 / 2,267,602 | 1.31 / 1.05 |

The cache adds 63–64% to the image, as in S7.

**M1's pending limit** (S7's amendment 2), attempts per limit:

| Condition | 15 | 14 | 13 |
|---|---:|---:|---:|
| 512 at 10% | 338 | 22 | 0 |
| 512 at 25% | 321 | 38 | 1 |
| 512 at 50% | 316 | 42 | 2 |
| 1,024 at 25% | 285 | 72 | 3 |

No attempt went below 13, so M1 never fell back to M's packet.

**Filter refusals** (S7's amendment 1).

- The filter refused 19 writes, 3, 2, 5 and 9 per condition, of 9 generator notes in 9
  histories.
- All 9 notes have the form "Project: revisión", then an 8-character hex serial, then
  "sin novedades". This is the form S7 logged.
- None was a required or supporting record. The full list of (history, condition,
  record) is in the gate file.
- Every real-account arm read the same account.

## What happened

- **The integration behaves as specified.**
  - With the flag on, `status` is stored like any kind. With it off, it is refused with
    master's message.
  - CS equals C7 on every snapshot that names a tagged project.
  - CS, C7 and CSI each equal themselves with and without the cache (DEV).
  - Zero breaches in 12,960 attempts.
- **The status kind carries status into the selection when the writer gives it.**
  - Under W100, CS solved every ambiguous task, and its resume rule found the right
    project every time.
  - Its cost is C7's.
- **It carries almost nothing when the writer drops tags.**
  - Under W50, a status note needs its project and its kind to enter the view. An
    ambiguous task needs that for two records.
  - That happened in 1 of 30 histories, against a design rate of 1 in 16.
  - Under W50 the resume rule is mixed. It found the right project on 28 of 68 unnamed
    resume snapshots, against C7's 27. With notes untagged or unkinded, the newest
    status in the view can belong to another project.
- **Short IDs gain the most on the resolved path.**
  - +252 net pooled over the 512 conditions, with no task lost.
  - Under W100, CSI matches or passes S on the labels, with slightly cheaper IDs.
- **The remaining gap to S is mostly W50.** CSI − S is 0, +12, +7 and +6 under W100, and
  −46, −78, −36 and −44 under W50.

## Limits

- **Scope.** One synthetic generator family (S5's, unchanged), one machine and automatic
  scoring. The four conditions are repeated measures of the same 360 tasks.
  Descriptive only.
- **The writer** is a policy, not an assistant.
  - W50 drops the project and the kind independently, each with probability 0.5. That
    is a design share, not a measured rate. Real tagging errors may be correlated, for
    example an assistant that never gives a kind.
  - The alternation by override value is S7's (its amendment 3).
- **The status note is templated.** The generator writes it as "Fase de seguimiento" or
  "Fase de …". So on this workload a kind inferred from the text is easy, and that
  would not measure real status notes.
- **Short IDs.**
  - All were 8 characters here. Accounts with more memories, or IDs that share
    prefixes, may need longer ones.
  - No tool accepts them yet.
  - The run counted tokens with GPT-2, for equal budget with every arm. The hook in
    production fits by characters: 8 against 36.
- **The ID comparison with the label arms** is not equal, as above.
- **Cost.**
  - Single host and one process. The run took 4 h 6 min.
  - The process listings at the start and end show 11 and 9 idle Python processes.
    CPU load was 5% at both.
  - Writes were timed with the ranker loaded and warm.
- **Dependencies.** As in S7, the run read `cryptography` and `mcp` from the local
  INFINITO install's site-packages, after the environment's own. The manifest pins them.
- **Post hoc.** These were tabulated after the audit and did not affect the verdict:
  - the W50 draws on the ambiguous records;
  - the split of resume tasks by how they resolved;
  - CS's losses to C7 and R;
  - the ID-token sample;
  - the CSI comparisons with S by writer.

## Next

**By protocol.** Gate 7 passes, and gate 2 fails only under W50. That branch reads:

> status depends on tagging. The next protocol makes tags reliable first, through the
> writer's instructions or a project and kind inferred from the text. It is
> preregistered. No phase 3.

The ID rule holds, and its branch reads: "If CS fails but the ID rule holds, short IDs
carry over to the next candidate."

**For that protocol to weigh.** These are not decided here:

- **Two fields on two records.** An ambiguous task needs the status note and the rival's
  action, each with its project and its kind.
  - Making only projects reliable would still leave each kind at W50's rate.
  - Making only kinds reliable would leave each project at W50's rate.
- **Inference must be tested on text it was not built from.** The generator's status
  note is one template. A rule that infers `status` from "Fase de" would pass here
  without showing anything about real notes.
- **With reliable tags, the continuity mechanism is complete on this workload.** Under
  W100, CS solved every ambiguous task and found every resume project. What remains under
  W100 is the resolved path at higher density, where CSI already matches S.
- **Short IDs need tool support before any phase 3.** Every tool that takes a memory ID
  would have to accept them.

Gates 1, 3 and 7 hold on fresh data:

- CS loses nothing to the real route;
- CS beats RAG at equal budget, by +354 net pooled over the 512 conditions;
- the status kind accounts for +31 to +46 continuity tasks over C7.

Nothing in production changes from S8. The flag stays off by default, `KINDS` is
unchanged, and no tool returns the packet.

## Audit

SHA-256 of the outputs:

| File | SHA-256 |
|---|---|
| runs | c8c8f4290af181f59c48dfa50adb0d95cea0dc72bc8749a9d707a2c638c719fb |
| writes | fb5fbe8e290e705762a4186324ee1bea51f11775930174e83bbc3f54fcfa7a66 |
| cells CSV | d0ce9212fc4027628e59a2da94a8dd503a14747fce9b51893be96bef855c7403 |
| groups CSV | 78d1f0d54252b0e68b64b161bbce8117c1bef920b6ca7c1913c3cb258378971f |
| gate | acffe890e20ec5b5addc4e5e21c9de7c804e8ff532045084b4e61cf6a0db0d8e |
| audit log | 9e60816785b0af08717c2fd264993f31ab9d956ff77eaf0164cb3411f9f09202 |
| manifest | 2437af4c13b1a6ea2aefc5b459bb6901ca444fb41e6123c7d6d7f9f7d711da4d |

To reproduce the audit:

1. Make a `git archive` of 2566a8e with `core.autocrlf=false`.
2. Set these environment variables:
   - `S1_MODEL_CACHE` to the pinned model cache;
   - `S5_RANKER` to a ranker folder written by `python -m observatory.s5_trial ranker
     FOLDER` (its files are hashed in the manifest);
   - `INFINITO_ADAPTIVE_CONTEXT=on`;
   - `S7_SITE` to a site-packages with the pinned `cryptography` and `mcp`.
3. Run `python -m observatory.s8_audit audit ROOT MANIFEST`. The run itself is
   `python -m observatory.s8_trial run ROOT MANIFEST`.

**The cells** hold S7's fields, plus:

- `resolved_by`: `name`, `resume`, or empty when no project was found;
- `entries`: memories in the packet;
- `status_target_built`: whether the evaluator's status record was in the view.

`status_records` and `status_shown` are the view's size and how many of its records the
packet shows. S rows copy P's cell on resolved snapshots and H's on unresolved ones.

**The groups** add:

- `resume_target`;
- `ambiguous_status_in`, `ambiguous_rival_in`, `ambiguous_both_in`,
  `ambiguous_status_built`, `ambiguous_status_records` and `ambiguous_status_shown`;
- paired wins and losses against every arm;
- wins and losses on continuity and NS against M, M1, R, C7 and CS.

**DEV** used 18 histories with their own seeds and ran once. It was never scored, and its
timings were not read.

- 72 jobs: 0 write errors, 60 merges and 0 refusals.
- 0 attempt errors, and zero invalid, breached or provenance-faulty attempts in any arm.
- C7, CS and CSI were each equal with and without the cache on 216 of 216 attempts.
- CS equalled C7 on 52 of 52 snapshots that name a tagged project.
- There were 0 short-ID faults.
