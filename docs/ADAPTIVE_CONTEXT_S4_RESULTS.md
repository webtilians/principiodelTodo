# S4 — link traversal vs semantic RAG with project recency, joint cost

[Protocol](ADAPTIVE_CONTEXT_S4_PROTOCOL.md) frozen 31e9738 on the merge of S3-C
(9698b0d) and S3-A (6686767). Code locked 9c7e7e0–5e3f4d1,
[manifest](ADAPTIVE_CONTEXT_S4_MANIFEST.json) pushed 526cc6b at 15:46:24Z, before
measurement (run 15:46:36–16:37:20Z). [All 7,200 attempts](ADAPTIVE_CONTEXT_S4_CELLS.csv)
and [80 groups: fidelity level or all levels × arm × condition, with paired differences](ADAPTIVE_CONTEXT_S4_GROUPS.csv).

**Decision: L fails the preregistered gate at every fidelity level, and the cost
gate fails.** Per protocol, go RAG-first. P becomes the reference packer, the
adaptive map stops as a ranker, and links return only as a preregistered add-on
to P. P is not a finished packer: it collapses at 50% density and fails
unnamed ambiguous queries, where L and D hold. No production change. This
synthetic partition is consumed. No human adjudication or claim about live users.

## Exact action with required evidence

Non-structural tasks (switch, correction, forget, distractors), out of 80 per level:

| Fidelity, direct/stale/missing | Condition | A recall | R semantic | P R+project recency | D fast | L D+links |
|---|---|---:|---:|---:|---:|---:|
| 75/15/10 | 512 at 10% | 0 | 10 | 80 | 80 | 80 |
| 75/15/10 | 512 at 25% | 0 | 5 | 73 | 16 | 43 |
| 75/15/10 | 512 at 50% | 0 | 2 | 13 | 7 | 35 |
| 75/15/10 | 1,024 at 25% | 0 | 2 | 13 | 7 | 35 |
| 50/25/25 | 512 at 10% | 1 | 6 | 80 | 80 | 80 |
| 50/25/25 | 512 at 25% | 0 | 4 | 74 | 21 | 37 |
| 50/25/25 | 512 at 50% | 0 | 2 | 11 | 8 | 28 |
| 50/25/25 | 1,024 at 25% | 0 | 2 | 11 | 8 | 28 |
| 25/25/50 | 512 at 10% | 1 | 4 | 80 | 80 | 80 |
| 25/25/50 | 512 at 25% | 0 | 0 | 76 | 10 | 23 |
| 25/25/50 | 512 at 50% | 0 | 0 | 8 | 4 | 14 |
| 25/25/50 | 1,024 at 25% | 0 | 0 | 8 | 4 | 14 |

All 360 tasks, levels pooled, at 512-10 / 512-25 / 512-50 / 1,024-25: A 2, 0, 0, 0;
R 24, 10, 4, 4; P 300, 277, 45, 45; D 346, 142, 93, 93; L 346, 198, 151, 151.

## Gate

| Fidelity | L − R net, NS, 512 at 10/25/50% | L − P net, NS, 512 at 10/25/50% | Pooled vs R / P, need ≥ +24 | D-solved lost | 1,024: vs R / P | Verdict |
|---|---|---|---|---|---|---|
| 75/15/10 | +70 / +38 / +33 | 0 / −30 / +22 | +141 / −8 | 0 / 0 / 0 | +33 / +22 | fail |
| 50/25/25 | +74 / +33 / +26 | 0 / −37 / +17 | +133 / −20 | 0 / 0 / 0 | +26 / +17 | fail |
| 25/25/50 | +76 / +23 / +14 | 0 / −53 / +6 | +113 / −47 | 0 / 0 / 0 | +14 / +6 | fail |

L fails gate 2 (net loss to P at 512 at 25%) and gate 3 (pooled margin over P)
at every level. It passes gates 1, 4 and 5 everywhere.

Zero errors, missing results, token mismatches, overflows, leaks or invalid link
provenance in 7,200 attempts. Independent GPT-2 recount matched every input.
Peak 2,000 tokens (A 463). The untimed pass found all 2,880 D and L packets,
with their links, byte-identical to S2 D and S3-B L. No attempt of any arm had
the required evidence and then answered wrongly; every failure lacked evidence.

## Cost gate

p95 in milliseconds, nearest rank, 360 attempts per arm and condition, levels pooled:

| Condition | A | Limit 1.5 × A | D | L | L / A | R | P |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 at 10% | 9.66 | 14.49 | 17.96 | 20.19 | 2.09 | 1,216 | 1,222 |
| 512 at 25% | 9.67 | 14.50 | 24.29 | 33.95 | 3.51 | 1,210 | 1,231 |
| 512 at 50% | 9.26 | 13.89 | 35.75 | 44.64 | 4.82 | 1,215 | 1,214 |
| 1,024 at 25% | 16.44 | 24.65 | 36.13 | 45.98 | 2.80 | 2,439 | 2,454 |

**L misses the limit at every condition.** D alone would also miss it, at 1.9–3.9 × A.
The fast D/L cost grows with target notes and the S2 gate is measured here for the
first time against A on the same histories. Times include retrieval and the reader;
the checkpoint write, 9.0–9.5 ms on average, is timed separately. A returns about
300 tokens (k=5): a cheap reference that solved 2 of 1,440 task-conditions.

## What happened

- **P wins at moderate density and collapses at high density.** At 512 at 25%,
  P solved 223 of the 240 pooled NS tasks, L 103 and D 47. At 512 at 50%, P
  solved 32, L 77 and D 19. With 256 matched records and room for about 50,
  fusion mixes high-cosine older notes with recent ones; the answer's recency
  rank had median 33 (11–51). P beat R everywhere: +220, +214 and +28 net NS
  at 10, 25 and 50%, no losses.
- **D's lexical sort is the mechanism of its losses.** D orders target notes by
  shared query words, then recency. With the new wording, notes whose verb or
  template shares a query word jump ahead. The answer's position in that order
  had median 27 at 25% and 54 at 50%, against recency ranks of 17 and 33. Of the
  31 pooled NS answers that share a word with the query, D solved 23 at 25% and
  19 at 50%; of the 209 that share none, 24 and 0.
- **Overrides need a note the lexical sort drops.** Priority notes name only a
  series and rarely share a word, so D and L kept the override note in 41 of 120
  override NS tasks at 25%, P in 119. At 25%: cancel P 53/60, L 11, D 6;
  reprioritize P 52/60, L 14, D 4; plain P 118/120, L 78, D 37. At 50% no arm
  solved more than 3 of 120 override tasks.
- **Links add what they point at, in proportion to fidelity.** L followed 131
  links at 512 at 25% and 152 at 50%, 92 and 108 to the answer. Against D it won
  56 and 58 tasks and lost none in any condition. At 50% its gain over D was +28,
  +20 and +10 at the three fidelity levels. Direct-linked NS tasks at 50%: plain
  64 of 64 solved, cancel 3 of 25, reprioritize 0 of 31; the link restores the
  answer but not the override note. Stale and missing links gave L exactly D's
  result.
- **R still collapses with the new wording.** R solved 20, 9, 4 and 4 of 240 NS.
  Answers sharing a query word fared better but stayed low: 9 of 31 at 10%,
  against 11 of 209. The S3-C collapse was not only the no-overlap verbs;
  project filter and recency, which P adds, is what recovered it.
- **Structural strata.** Ambiguous: D and L 60/60 in every condition; R and P 0,
  never with both statuses (P equals R without a named project). Their literal
  ACLARAR in 151 of 240 is the free answer without evidence. Resume: P 60, 54,
  13, 13 of 60; D and L 46, 35, 14, 14. P reaches deep originals as raw records,
  D only through work notes.
- **1,024 at 25% vs 512 at 50%.** Same target records. Every arm gave the same
  outcome on every task in both conditions. P fills its budget with matched
  records first, so the 512 extra other-project records never enter. R's raw
  coverage halved, 10.3% to 5.2%.

## Points raised before the audit

Requested by the user during S3-C, for discussion only. Nothing frozen was re-scored.

- **The cost reference barely answers.** A solved 2 of 1,440 task-conditions. Next
  to accuracy, NS of 240 pooled and p95 ms:

  | Arm | 512 at 25%: solved / p95 | 512 at 50%: solved / p95 |
  |---|---|---|
  | A | 0 / 9.7 | 0 / 9.3 |
  | R | 9 / 1,210 | 4 / 1,215 |
  | P | 223 / 1,231 | 32 / 1,214 |
  | D | 47 / 24.3 | 19 / 35.8 |
  | L | 103 / 33.9 | 77 / 44.6 |

  Among arms that solve tasks, the fast D/L run 27–51× faster at p95 than R and P.
  The cost verdict stands as preregistered. Whether 1.5 × A is the right bar is a
  question for the next protocol.
- **Positives that held.** All 2,880 fast D and L packets equalled S2 D and S3-B L.
  The S3-A speed-up was not re-timed, because the equality pass is untimed.
  There were zero leaks and overflows in 7,200 more attempts, which makes 9,996
  across S2, S3-C and S4. L lost no D-solved task at any condition or fidelity
  level. On stale-linked NS tasks L matched D exactly, so stale links did no
  harm.
- **Design lessons.** Project filter plus recency beat pure embeddings: P − R
  was +220, +214 and +28 net NS. Links add on top only where D's packet lacks
  the answer: L − D was +56 and +58. D and L still spend about 17 entries per
  packet on map pointers with no evidence. P carries none and fits 43–50 target
  notes against D's 26–28. S4 does not isolate the map pointers, so dropping
  them alone remains untested. Under the RAG-first plan the question becomes
  whether P needs any map at all. Validated links are consistent with linking
  memories across stages, but they are not proof of it. They helped only where
  they existed: with 25% direct links, L gained +10 over D at 50%.
- **Porting.** L was not confirmed, so porting fast D and links to
  `src/infinito3/` is not the next step.

## Limits

- **Scope.** One synthetic generator, one machine, automatic scoring. The four
  conditions are repeated measures of the same 360 tasks, not replications.
  Descriptive only.
- **Reader.** New and frozen before data. Real cancellation and priority
  language is broader than three verbs each.
- **P.** Fusion constant 60 and the matched-first rule were fixed before data;
  no variant was tried. Without a named project P equals R, which fails the
  ambiguous stratum by construction. P reuses R's packing loop, so it costs what
  R costs.
- **Link fidelity** levels are design shares, not measured in real use.
- **Cost.** Single host, one process. Contention: the scripted process listings
  at start and end failed on Git Bash path conversion. A listing taken about
  30 s into the run showed only the run and 19 idle local MCP and inbox servers;
  CPU load sampled 5% before and 2% after. Not sampled during the run. No other
  measurement lock was held. Every arm ran once on a public warm-up history
  before timing.
- **Post hoc.** Splits by link, override and shared words per arm were tabulated
  from the published cells after the audit and did not affect the verdict.

## Next

Per protocol, go RAG-first: P is the reference packer, the adaptive map stops as
a ranker, and links return only as a preregistered add-on to P. That
preregistration must face, on fresh seeds and without tuning here, what S4
showed P lacks: recall at 50% density (L kept 77 NS tasks, P 32), unnamed
ambiguous queries (D/L 60 of 60, P 0), override notes at high density, and cost
(P inherits R's ~1.2 s p95 at 512; the fast D/L still miss 1.5 × A). No
production change before then.

## Audit

Runs SHA-256: 3668d74186a43286394176709c1f00fda2cdb024432741bfc35dc00b81ed10ed.
Cells CSV 01f0a6fe455c3cfce00c76ac7588579642926dd0b5009a6d05e511fa421fb775,
groups CSV 12619535d21c85814ffc661c7c8bdec6abdc1ed4d77c4310ccf76e5f4a0793d1,
equality log 00e18ed5deeef81564d84f554c18d23e316f7c6648db5d1de77bc4ff8bb9a79f.
Use a `git archive` of 5e3f4d1 with `core.autocrlf=false`, the pinned S1 model
cache and the retained local outputs. Then run
`python -m observatory.s4_trial equality ROOT MANIFEST` and
`python -m observatory.s4_audit audit ROOT MANIFEST`. The cells give the
anonymized task, fidelity level, condition, arm, stratum, link, override, answer
layer, outcome and diagnostics: `rank` is the answer's recency rank among visible
target notes, `d_rank` its position in D's topic order (0 for deep answers),
`shared` the answer's words shared with the query besides the project name and
`over_in` whether the override note was credited. In groups, level `all` pools the
three levels, `_R`, `_P` and `_D` compare with those arms at the same level and
condition, and `_ns` restricts to non-structural tasks. DEV had 18 histories
with their own seeds, was used for validity only (zero invalid or breached
attempts, P equal to R on 12 unmatched snapshots, fast D/L equal on 144) and was
never scored.

After measurement, `tests/test_adaptive_context_s4_v3.py` gained one line: the P/R
test skips when numpy is absent, as in CI, where the core is standard-library
only. Its manifest hash is that of 5e3f4d1. Audit from that revision.
