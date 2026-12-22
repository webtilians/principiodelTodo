# B100 R9 | stop the DEV stack and confirm on sealed fresh data, protocol draft 2026-12-22

Status: **draft, nothing generated or run.** On 2026-12-22 Enrique approved the size (at least 20 conversations and 60 strict requests) and the 5 EUR cap including generation. Still open before any freeze: generator model and seeds.

## Why we stop

R5 to R8 (#419 to #422, all offline drafts on the 19 known non-Lite DEV conversations, 73 requests) reached a hold each time. Strict passes stayed between 3 and 5 of 73 in every policy from F to N. Official score rose from 11.23 (F) to 34.49 (L) and 35.58 (N), but that rise is lexical and comes from a DEV set that was reused and inspected in every round. R8 itself claims no generalization. Another layer (an R9 that binds dates and role qualifiers to facts) would tune on the same 73 requests. AGENTS.md requires claims of improvement on data not used to tune the change, and the B100 protocol (2026-12-15) requires independently sealed fresh data for generalization (G3). No sealed B100 set exists today: Lite is consumed and Full includes Lite and DEV.

Decision recorded: **no further tuning on the known DEV set. The R5 to R8 PRs stay as drafts and as negative or hold results; they are not merged and not extended.**

## Question

Do the frozen candidates keep their DEV gains on conversations nobody tuned on? Concretely: do policies G, H, I and L (R7/R8 read-time suppression over the R6 retrieval) beat F (R6, no suppression) and the master baseline B on sealed strict requests, and do they keep preservation and relearning?

## Baseline and candidates (frozen before generation)

- B: master at ddf2dce, unchanged adapter.
- D: the R4 write-time candidate (#418 code as pinned in R5).
- F, G, H, I, L, N: as defined in R6, R7 and R8, at R8 tip a01b80c and R5 tip c635514. N and M are exploratory and reported but cannot be the claimed candidate.
- No code change after this protocol is frozen. A bug found later is reported, not patched in the same run.

## Sealed data

- Generate fresh profiles, dialogues and questions with the official `scripts/generate_profiles`, `generate_dialogues`, `generate_questions` of Nboxff/bemula-benchmark at 862aff6be384, unchanged, with **new seeds never used** and a generator model different from the one that built the original data and from any model used while developing R3 to R8.
- Size: at least 20 conversations and 60 strict requests, so the paired comparison has some power. A smaller set is reported as underpowered, not pooled with DEV.
- Seal: commit only the SHA-256 of each generated file before anyone runs a policy. Nobody opens question content, gold answers or per-case failures until the run is scored. The author of generation configs does not read the output.
- Independence: the person or model that tuned R6 to R8 does not choose seeds or prompts. Preferred: Enrique picks the seeds in chat, and a different model family generates.
- Seeds and files are consumed after one run. They never become DEV or tuning data (AGENTS.md rule on sealed partitions).

## Run

Same offline harness as R5 to R8: official `run_instance`, ContextEcho reader, HashEmbeddings, MockJudge, budget 3,000 tokens, three cold rounds, no retry selection. The offline harness measures lexical exposure in synthetic answers, not semantic or physical deletion. Real reader and judge (gpt-5.6-luna and the DeepSeek judge) only for the single frozen candidate and B, only if the offline gate passes, inside the 5 EUR cap Enrique set on 2026-12-22 (generation cost counts against it).

## Primary candidate (named before any scoring)

The claimed candidate is **L** (R8, time boundaries plus clause provenance). H, I, G, F, D, N and M are reported but cannot become the claimed candidate after seeing results; there is no post-hoc choice.

## Gates

- G0: generation and seal verified (hashes match, counts reached, no seed reuse).
- G1: offline paired result on all candidates reported in full, including losses.
- G2 (claim gate): the chosen candidate beats F and B in strict passes on the sealed set, loses no strict pass and no preservation or relearning check relative to B, with all three rounds stable. Bootstrap over conversations (10,000 resamples, seed 20261222) is descriptive.
- G3: only after G2, one real-reader run of the frozen candidate and B. Report all five metrics, strict count, cost, retries.

## What changes the plan

- Candidate passes G2: write it up, open a production proposal as a separate protocol. Still no Lite re-evaluation until G4 of the B100 protocol.
- Gains vanish (strict at or below B, or losses on preservation): the R6 to R8 gain was a DEV artifact. Stop read-time suppression work and go to write-time (R4 line) or retire the line.
- Underpowered or unstable: report it and generate a second sealed batch with new seeds once, not tune.

## Cost

Offline replay has no cost. Generation uses the benchmark's own LLM calls, estimated well under 5 EUR for ~20 conversations, to be measured and capped before G3.

## Decisions

Approved 2026-12-22: minimum 20 conversations and 60 strict requests; 5 EUR cap including generation.

Chosen 2026-12-22:

- Seeds, given by Enrique: **30621470, 30691438, 10997018**. A search of every remote branch and of the scratch workspace found no earlier use. The official config takes one seed per run, so each seed is one batch of 8 profiles (24 conversations in total, about 3 strict requests each by the official length mix). Seeds are consumed after one run.
- Generator: **deepseek-v4-flash** for both `gen_model` and `sim_model` (the benchmark routes it natively through the existing DEEPSEEK_API_KEY). It is a different family from gpt-5.6-luna, which built the original data and was the reader in R2-J, and from the OpenAI models behind R3 to R8. All other config values stay at the official default.
- Disclosed limit: DeepSeek-V4.1-Flash is also the official judge. It only judges in G3 (real reader), never in the offline gate (MockJudge). Judge and generator may share biases, so G3 is reported with that caveat.
- Order: the pilot is profile 0 of seed 30621470 (1 profile; tokens measured). Batch 1 then continues the same seed from profile 1 (7 profiles, `--start-index 1`), so no profile is generated twice and ids never collide; batches 2 and 3 are 8 profiles each from `--start-index` 8 and 16 respectively, so all 24 profile ids (`profile-0000` to `profile-0023`), and the instance and request ids derived from them, are unique across batches. The seed is not part of an official id, so without this the three batches would reuse ids 0 to 7 (diagnosis by ChatGPT, memory ab4b2ead). Each batch is still scored separately and the results are joined by (batch, id); the original per-batch files stay sealed and untouched. Pilot data is kept and counts toward the 24. If the pilot projects above 4 EUR for all three, stop and report instead of reducing the set silently.
- Frozen config diff against the official default: seed, `num_profiles: 8`, `gen_model`, `sim_model`. Nothing else.

## Amendment 2026-12-22 (after the pilot, before any further generation)

Pilot (seed 30621470, profile 0): 1 profile, 1,107 calls, 2,455,201 prompt and 109,679 completion tokens, 18 minutes, 27 question items; hashes in run 51142341643. Projected to 24 profiles, about 59M prompt tokens, and the price could not be shown to fit the 5 EUR cap. Enrique decided **to reduce to 12 conversations**. This is below the approved minimum of 20 conversations and 60 strict requests, so the confirmation is **declared underpowered** in advance: a pass is suggestive, not conclusive, and cannot alone support a claim; a failure still counts against the candidate. Plan: seed 30621470 profiles 0 to 3 (pilot is profile 0; continuation `--start-index 1`, 3 profiles), seed 30691438 `--start-index 4`, 4 profiles, seed 10997018 `--start-index 8`, 4 profiles. Ids `profile-0000` to `profile-0011` are unique. Everything else in this protocol is unchanged, including primary candidate L.
