# S5 — hybrid packer: project recency, status records and links, against the real MCP route

[Protocol](ADAPTIVE_CONTEXT_S5_PROTOCOL.md) frozen 49fd362 on master ccb6a1a.

- Code locked at 9603393–de59f33.
- [Manifest](ADAPTIVE_CONTEXT_S5_MANIFEST.json) committed 2627d88 at 21:21:09Z and on
  origin before the measurement lock was taken at 21:21:18Z. The lock was held until
  22:11:41Z, and the run itself took 50 min 21 s.
- [All 11,520 cells](ADAPTIVE_CONTEXT_S5_CELLS.csv): 10,080 attempts plus the derived S.
- [Groups](ADAPTIVE_CONTEXT_S5_GROUPS.csv): fidelity level or all levels, by arm and
  condition, with paired differences.

**Decision: H passes the accuracy gate at every fidelity level, then misses the cost
bar by 1.41 ms.** What H passed:

- Gates 1–4 at every level.
- The link rule at every level.
- No task the real MCP route solves is lost.
- A continuity gain over that route at every condition.

What H missed: p95 with 1,024 memories is 151.41 ms, against 150. With 512 it is about
78 ms. By protocol, the next step is cost work on the packer only, under the equality
rule, with no accuracy work. H is not yet the phase-2 candidate of #365. No production
change. This synthetic partition is consumed.

## Exact action with required evidence

All 120 tasks per fidelity level:

| Fidelity, direct/stale/missing | Condition | A recall | M MCP hook | R semantic | P project recency | D fast | L D+links | S P+status | H hybrid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 75/15/10 | 512 at 10% | 2 | 2 | 9 | 100 | 116 | 117 | 120 | 120 |
| 75/15/10 | 512 at 25% | 0 | 0 | 2 | 86 | 53 | 77 | 106 | 116 |
| 75/15/10 | 512 at 50% | 0 | 0 | 0 | 13 | 34 | 62 | 33 | 76 |
| 75/15/10 | 1,024 at 25% | 0 | 0 | 0 | 13 | 34 | 63 | 33 | 76 |
| 50/25/25 | 512 at 10% | 1 | 0 | 10 | 100 | 114 | 114 | 120 | 120 |
| 50/25/25 | 512 at 25% | 0 | 0 | 2 | 87 | 54 | 67 | 107 | 111 |
| 50/25/25 | 512 at 50% | 0 | 0 | 0 | 12 | 35 | 52 | 32 | 59 |
| 50/25/25 | 1,024 at 25% | 0 | 0 | 0 | 12 | 35 | 52 | 32 | 59 |
| 25/25/50 | 512 at 10% | 1 | 1 | 8 | 100 | 112 | 112 | 120 | 120 |
| 25/25/50 | 512 at 25% | 0 | 1 | 3 | 80 | 50 | 56 | 100 | 102 |
| 25/25/50 | 512 at 50% | 0 | 0 | 1 | 14 | 31 | 39 | 34 | 45 |
| 25/25/50 | 1,024 at 25% | 0 | 0 | 1 | 14 | 31 | 39 | 34 | 45 |

All 360 tasks, levels pooled, at 512-10 / 512-25 / 512-50 / 1,024-25:

| Arm | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% |
|---|---:|---:|---:|---:|
| A | 4 | 0 | 0 | 0 |
| M | 3 | 1 | 0 | 0 |
| R | 27 | 7 | 1 | 1 |
| P | 300 | 253 | 39 | 39 |
| D | 342 | 157 | 100 | 100 |
| L | 343 | 200 | 153 | 154 |
| S | 360 | 313 | 99 | 99 |
| H | 360 | 329 | 180 | 180 |

The 1,024 condition holds the target records of 512 at 50%, so the two are not added.

## Gate

| Fidelity | H − P net, 512 at 10/25/50% | H − L net, 512 at 10/25/50% | Pooled vs P / L, need ≥ +36 | Lost tasks P and L both solve | 1,024: vs P / L | Verdict |
|---|---|---|---|---|---|---|
| 75/15/10 | +20 / +30 / +63 | +3 / +39 / +14 | +113 / +56 | 0 / 0 / 0 | +63 / +13 | pass |
| 50/25/25 | +20 / +24 / +47 | +6 / +44 / +7 | +91 / +57 | 0 / 0 / 0 | +47 / +7 | pass |
| 25/25/50 | +20 / +22 / +31 | +8 / +46 / +6 | +73 / +60 | 0 / 0 / 0 | +31 / +6 | pass |

**Validity.** All clean:

- Zero errors, missing results, token mismatches, overflows, leaks or invalid link
  provenance in 10,080 attempts. An independent GPT-2 recount matched every input.
- Peak 2,000 tokens (M 1,258, A 426).
- The untimed pass compared 6,960 packets, all identical:
  - Fast P against S4 `project_rag`.
  - H against its full-recount reference.
  - H without links against P on the 1,200 resolved snapshots.
  - Fast D/L against S2 D and S3-B L.
- In no arm did an attempt hold the required evidence and then answer wrongly.

**Links.** On resolved tasks, H − S net at 512 at 10/25/50%. The rule needs ≥ 0 at
each condition and > 0 pooled:

| Fidelity | H − S on resolved | Pooled | Rule |
|---|---|---:|---|
| 75/15/10 | 0 / +10 / +43 | +53 | pass |
| 50/25/25 | 0 / +4 / +27 | +31 | pass |
| 25/25/50 | 0 / +2 / +11 | +13 | pass |

S, P plus status records without links, fails gates 1 and 4 at every level. It loses
to L at 50% density: −29, −20 and −5. S is not a candidate.

**Milestone #365**, levels pooled, 360 tasks per condition:

| Check | 512 at 10% | 512 at 25% | 512 at 50% | 1,024 at 25% | Result |
|---|---:|---:|---:|---:|---|
| 5. Tasks M solves and H fails | 0 | 0 | 0 | 0 | pass |
| 6. H − M net on 120 continuity tasks, need ≥ +12 | +120 | +112 | +88 | +88 | pass |
| 7. H p95 ms, need ≤ 150 | 78.85 | 78.01 | 77.99 | **151.41** | **fail** |

## Cost

p95 in milliseconds, nearest rank, 360 attempts per arm and condition, levels pooled:

| Condition | A | M | R | P | D | L | S | H | H / A | H / M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | 9.71 | 717 | 1,242 | 76.66 | 18.82 | 20.59 | 76.10 | 78.85 | 8.12 | 0.11 |
| 512 at 25% | 9.60 | 673 | 1,227 | 74.03 | 24.72 | 34.53 | 74.19 | 78.01 | 8.12 | 0.12 |
| 512 at 50% | 9.42 | 589 | 1,224 | 76.08 | 35.31 | 45.50 | 75.90 | 77.99 | 8.28 | 0.13 |
| 1,024 at 25% | 17.44 | 1,349 | 2,549 | 141.66 | 37.35 | 47.93 | 141.66 | 151.41 | 8.68 | 0.11 |

H's p50 is 65–66 ms with 512 records and 121 ms with 1,024.

- **Where H's time goes.** Most of it is embedding the query and every raw record at
  query time, about 60 ms per 1,024 texts on this host, plus the per-entry GPT-2
  counts. P does the same work and costs 141.66 ms.
- **The fast packer.** It cut P from S4's 2.45 s to 142 ms at 1,024 with identical
  packets.
- **Timed separately:** the checkpoint write takes about 10 ms. Loading M's store takes
  44 ms with 512 records and 87 ms with 1,024.

## What happened

- **H combines the strengths of P and L.**
  - At 512 at 25%, H solved 329 of 360 against P 253 and L 200. Against L it won 131
    tasks and lost 2.
  - At 512 at 50%, H solved 180 against L 153 and P 39. It won 32 and lost 5 against L,
    and won 141 with no loss against P.
  - H lost no task that both P and L solve, in any condition.
- **Status records hold the unnamed queries.** H and S solved 60 of 60 ambiguous tasks
  in every condition, against P 0.
- **Links on resume.** H solved resume at 60, 52, 28 and 28 of 60, against P 60, 51, 10
  and 10, and L 43, 34, 17 and 17. H follows links on resume queries that resolve by
  recency, where L follows none.
- **Links add in proportion to fidelity.**
  - H followed 215 authorized links per condition: 150 to the answer on direct tasks
    and 65 to older actions on stale tasks. Only the newest checkpoint counts, so the
    older work note of multi-link tasks is never followed.
  - H − S on resolved tasks, pooled over 512, was +53, +31 and +13 across the three
    levels.
  - There was one loss: at 25/25/50 and 25% density, a stale link took the room a
    distractors task needed. It is H's only loss to P.
- **High density is still the weak spot.**
  - At 512 at 50%, H solved 92 of 240 NS tasks. Every failure lacked required evidence.
    The median recency rank of the answer among NS failures was 31.
  - Overrides stay hard at 50%. NS cancel solved 4 of 60 and reprioritize 12 of 60.
  - In 101 of the 129 failed override tasks, NS and resume, the override note was not
    in the packet. The link brings the answer but not the note, as in S4.
- **The real MCP route solved almost nothing.**
  - M solved 3, 1, 0 and 0 of 360, with full evidence in 3 and 1.
  - The hook returns the 20 memories closest in meaning: about 2,200 characters and
    at most 1,258 tokens. The dated next action and its overrides are rarely among them.
  - R solved 27, 7, 1 and 1.
- **1,024 at 25% against 512 at 50%.** P, D, S and H gave identical outcomes on every
  task in both conditions. L differed on one task (154 against 153).

## Limits

- **Scope.** One synthetic generator family (S4's design with new wording), one
  machine and automatic scoring. The four conditions are repeated measures of the
  same 360 tasks. Descriptive only.
- **Labels.** H reads project tags and the `current` status layer from the generator.
  Real memories carry a project only when an assistant gives one, and have kinds
  rather than a status layer. Untested here, as the protocol states.
- **M.** Each record is loaded as its own memory, with none merged or replaced, so the
  write path is not tested. The ranker's vector cache is emptied on every call, while
  production keeps it, so live latency is lower. The hook's pending recall needs
  memory kinds, which these records lack, and the account has no guidelines or views.
- **Cost.**
  - Single host, one process. The 1,024 p95 is 0.9% over the bar, within what a
    re-run on another host could move. The gate is applied as frozen.
  - Process listings at the start and end show the same seven idle Python services.
    CPU load was 7% before and 1% after.
  - The embedding cost is paid per attempt, with no cache across jobs.
- **Link fidelity** levels are design shares, not measured in real use.
- **Post hoc.** The loss breakdowns by stratum, override and link were tabulated after
  the audit and did not affect the verdict.

## Next

By protocol, the accuracy work is done. What is left is the packer's cost, under the
equality rule. The obvious candidate is to compute each memory's embedding and
per-entry token count when it is written, timed as the write, so the packets do not
change. That needs its own short preregistration:

- Fresh seeds.
- The same equality pass.
- p95 ≤ 150 ms with 1,024 memories.

If it passes, H goes to phase 2 of #365: an isolated candidate behind a flag, against
the real write path, filters and accounts, still against RAG at equal budget. Two
things stay open for phase 2:

- The real fidelity of the links. Here they came from synthetic checkpoints. In live
  use a writer such as MAM would produce them, and MAM-S1.7B was rejected on 17/12.
- High-density overrides.

## Audit

SHA-256 of the outputs:

| File | SHA-256 |
|---|---|
| runs | c7857fad0c4babb38f54774e8f37bcc441b2964cfc678d4f69ca1b6f060da055 |
| cells CSV | d26bea8f73b3c564f5b3dcc1a67cbdecdf7f810038e4d00d2d222595f3392271 |
| groups CSV | c8f31fcc992a7c8c9ca74c871c98f01d810903ca896ec9860357c0799b385462 |
| equality log | 52c4679107c6d096d75bc3f2c386a7c486732097548686c244dc12daf46e12d2 |
| gate | fabcdbad550e940c63879e22f06217698d261335ae8970f8d36674186421d447 |

To reproduce the audit:

1. Make a `git archive` of de59f33 with `core.autocrlf=false`.
2. Set `S1_MODEL_CACHE` to the pinned model cache and `S5_RANKER` to a ranker folder
   written by `python -m observatory.s5_trial ranker FOLDER`. Its files are hashed in
   the manifest.
3. Run `python -m observatory.s5_trial equality ROOT MANIFEST`.
4. Run `python -m observatory.s5_audit audit ROOT MANIFEST`.

What the cells hold, per attempt:

- Anonymized task, fidelity level, condition, arm, stratum, link, override and answer
  layer.
- `resolved`: whether P's rule resolved a project.
- The outcome.
- Diagnostics:
  - `rank`: the answer's recency rank.
  - `d_rank`: its position in D's topic order.
  - `shared`: answer words shared with the query.
  - `over_in`: whether the override note was credited.
  - `status`: `current` records in the packet.
  - `context_chars`: M's fitted size.
  - Links followed and where they point.

S rows copy P's cell on resolved snapshots and H's on unresolved ones. In the groups:

- Level `all` pools the three levels.
- `wins_X` and `losses_X` pair with arm X at the same level and condition.
- `_ns`, `_cont` and `_res` restrict to non-structural, continuity and resolved tasks.
- `lost_PL` counts tasks both P and L solve that this arm fails, and `lost_M` tasks M
  solves that this arm fails.

DEV had 18 histories with their own seeds and was used for validity only: zero invalid
or breached attempts, P equal to R on 12 unmatched snapshots, and 348 equality
comparisons identical. It was never scored.
