# S5 — hybrid packer: project recency, status records and links, against the real MCP route

Frozen 2026-12-17. Parent ccb6a1a (master with S4 merged, #372). Isolated
observatory research. No production writes. Written before any generator, arm,
reader or data. One combined experiment: it tests the hybrid, the contribution of
its links, and the candidate bar of milestone #365 in a single run.

## Question and baselines

At an equal 2,000 GPT-2 input tokens, does a hybrid packer H recover the next
action better than P and L separately, without losing tasks both of them solve?
H combines three parts:

- P's project-recency order.
- D's status records when no project is resolved.
- Validated one-hop links when a project is resolved.

In the same run, does H also meet the candidate bar of milestone #365?

- No task solved by the real MCP recall route is lost.
- A continuity gain over that route.
- p95 ≤ 150 ms with 1,024 memories.

What S4 left open, and what each part of H answers:

| S4 finding | Part of H that answers it |
|---|---|
| P solved 0 of 60 unnamed ambiguous queries per condition; D and L solved 60 of 60 | D's status records |
| P fell from 223 to 32 of 240 pooled NS tasks from 25 to 50% density, while L kept 77 | Links |
| P reused R's packing loop: about 1.2 s p95 at 512 records and 2.45 s at 1,024 | A fast packer |
| L lost to P at 25% density at every fidelity level, because D's lexical sort dropped the answer and override notes | P's order |

An external review of S4 read the arms as complementary. That review added up all
four conditions, which counts 512 at 50% twice, and its whole margin for L came
from the ambiguous stratum. S5 tests complementarity directly and preregisters it.

S2–S4 also compared against A (pinned `engine.recall`), not against the route
users have today. S5 adds that route as an arm.

Unchanged from S1–S4:

- GPT-2 tokenizer and potion-multilingual-128M.
- The prompt prefix, with the cap counted on the whole serialized input,
  headers included.
- The active-source guard and the SQLite work checkpoint.
- Zero follow-ups, local model snapshots and the pinned engine check.
- S2 scoring and S3-C blocked controls.
- The S4 generator design, nested pools, conditions and fidelity levels.
- Fusion constant 60.

## Arms, locked before data

- **A**: `retrieve(arm="A")`, pinned `engine.recall` k=5. Reported, not gated.
- **M**: the real MCP recall route, as the per-message hook reaches it. Load the
  records R sees into a fresh `SQLiteCognitiveMemoryStore`. These are the visible
  raw records: this account's, active, within the cutoff and with no sources,
  which is what the service would hold at query time.
  - Content is the text, and the ID is the record's ID.
  - Metadata `project` is the topic, when the record has one.
  - `said_at` is 2026-01-01 plus the event day.

  Call `AgentMemory(store, ranker=MeaningRanker)`:
  `.recall(query[:600], limit=20)`, as `remote.recall` does for the hook's
  arguments. Then:

  1. Prepend the hook's `CONTEXT_HEADER` and apply `remote_client.fit` at
     `HOOK_CHARS`.
  2. Serialize as `{"context": text}` after the common prefix.
  3. If the input exceeds 2,000 tokens, refit with 500 fewer characters until it
     fits.

  IDs are credited from the `[id]` that opens each line. The ranker folder is
  saved once from the pinned potion snapshot and hashed in the manifest. The
  remote views and guidelines add nothing to a synthetic account with neither,
  so they are not called. The production code runs from the archived revision,
  unchanged.
- **R**: `retrieve(arm="R")` unchanged, store-all semantic RAG.
- **P**: S4's P. Its order is unchanged: matched-project records by reciprocal
  rank fusion of cosine and recency, then R's order. Timed through the fast
  packer.
- **D**: `s3a_incremental.fast` unchanged.
- **L**: S4's `linked_fast` unchanged.
- **H**, new. Same raw records, prefix, embeddings, envelope and chronological
  rendering as R and P. One greedy pass admits each candidate if the packet still
  fits, skipping duplicates. H resolves the project exactly as P does, and its
  candidate order depends on whether a project is resolved:
  - **Resolved.** First, the sources of `s3b_links.authorized_links` (unchanged)
    over the matched projects, in the order it yields them. These come from the
    most recent validated checkpoint of each project, and only original or topic
    records of the same project count. Then P's fused order.
  - **Unresolved.** First, the visible `current` records, newest first by event,
    known and ID. This is D's status group, without work notes, map pointers or
    weights. Then R's cosine order.

  Provenance records each admitted linked source with its work note. Behaviour
  that follows from these rules:
  - On a resolved query with no authorized link, H equals P byte for byte.
  - On an unresolved query, H follows no link.
  - The two additions therefore act on disjoint queries.

**Fast packer**, shared by P and H. It keeps the greedy rule but counts GPT-2
tokens incrementally per entry, as S3-A did for D. The final payload is recounted
in full, and any difference is an error.

**Equality checks.** An untimed pass after the run requires identical packets on
every snapshot for each pair:

| Packet | Must equal |
|---|---|
| Fast P | S4 `project_rag` |
| H | A reference H that uses R's full-recount loop |
| H with links switched off, on resolved snapshots | P |
| D and L | S2 D and S3-B L |

**Derived S** = P + status records, with no run of its own. On resolved tasks it
takes P's outcome, and on unresolved tasks H's. This is exact by the third check.
H − S on resolved tasks is the links' own contribution on top of P.

E, B and C are not run.

## Reader

S4's reader, with three more cancellation verbs and three more priority verbs for
the new wording, frozen in `observatory/s5_reader.py`. On notes with S4's verbs
it must return S4's answer (tested).

## Workload: S4 design, new wording, fresh secret seeds

360 independent histories: three link-fidelity levels × six S1 strata × 20. The
S4 design is unchanged:

- Exact link counts per level and stratum: 75/15/10 has 15/3/2, 50/25/25 has
  10/5/5, and 25/25/50 has 5/5/10.
- In each non-ambiguous stratum, 10 plain, 5 cancel and 5 reprioritize tasks.
- The target and other-project noise cycles and the days.
- Correction, forget, future, late-known, foreign, cross-account and cyclic
  controls.
- Every generator assertion of S4 holds, including the reader label with all
  visible records and the necessity of every required ID.

New wording, used in no prior step: 30 project names and new tasks, query
templates, action verbs, cancellation and priority verbs, admin, related and
status notes. The overlap policy is S4's:

- Half the action verbs share a word with a named-query template.
- Some cancellation, priority, admin and related templates share query words.
- The answer's verb comes from the same pool.
- Project names share no word with any template.

The generator also asserts:

- Every visible record with no sources is raw, as R defines it.
- Every resolved project has a visible `current` record.

Conditions as S4: 512 raw records at 10, 25 and 50% target density, and 1,024 at
25%, from two nested ordered pools. 1,024 at 25% holds exactly the target records
of 512 at 50%. It is kept for the cost bar and for the arms that do not filter by
project. **No total adds 512 at 50% and 1,024 at 25% together.**

## DEV and execution

DEV: 18 histories, one per level and stratum, with their own fresh seeds. DEV is
used only for:

- Crashes, budget, leaks and provenance.
- Generator invariants.
- P equal to R without a match.
- Every equality check.
- M loading and fitting.

No success rate is computed on DEV. Nothing changes once measurement data exists.
Seeds of S1–S4 (DEV and main) and of the earlier Codex work folder are checked
and never reused.

**Run.**

- One local process, with OMP and OpenBLAS threads at 1. Models are warmed once
  on a public history.
- 360 × 4 conditions = 1,440 jobs in random order, seed 5181226, which also
  shuffles the arm order per job.
- Each job writes a fresh SQLite checkpoint and a fresh M store once, before the
  arms. Both writes are timed separately.
- Wall time per attempt includes retrieval, embedding and reading. No cache
  crosses jobs.
- 7 arms, 10,080 attempts, under the exclusive measurement lock.

**Archive and manifest.** The run uses a `git archive` of the locked revision with
`core.autocrlf=false`. Before measurement, push a manifest with SHA-256 of:

- Histories, labels and seeds.
- Committed code bytes and the production files M runs.
- Model and ranker files.
- The order seed and the revision.

Errors and missing results count as failures. No retries. Tests that need numpy
or local models skip without them, so CI stays green.

## Scoring and report

S4 rules. A success needs all required IDs credited, the reader's literal
expected action and no error, malformed result, token mismatch or breach. A
breach is:

- A blocked ID or prohibited string in the input or the answer.
- An input over 2,000 tokens.
- A link of L or H that is not a target work note pointing to its own source,
  credited and unblocked.

Report per level, condition and arm:

- Task sets: all 120 tasks, the 80 non-structural ones (NS) and the 40
  continuity ones (resume and ambiguous). Report also resolved and unresolved
  tasks.
- Success, full evidence, literal, tokens and peak, and ID precision.
- p50 and p95 by nearest rank, next to accuracy.
- Paired wins and losses against A, M, R, P, D, L and S, by stratum, link and
  override.

Diagnostics:

- Answer recency rank and answer words shared with the query.
- Whether the override note is in the packet.
- Links followed and where they point.
- Status records in unresolved packets.
- M's fitted size.

## Gate

**Validity.** Across all 10,080 attempts, zero of each:

- Errors, missing or malformed results, or token mismatches.
- Overflows, leaks or invalid provenance.
- Differences in any equality check.

**Accuracy**, at each fidelity level, all 120 tasks per condition:

1. At each of 512 at 10, 25 and 50%: H − P ≥ 0 and H − L ≥ 0 net
   (wins − losses).
2. Over those three conditions, 360 pairs: H − P ≥ +36 and H − L ≥ +36 net.
3. At each of those three: zero tasks solved by both P and L and failed by H.
4. At 1,024 at 25%: H − P ≥ 0 and H − L ≥ 0 net.

**Links.** Links stay in the candidate only if, at every level, on resolved
tasks, H − S ≥ 0 at each 512 condition and H − S > 0 pooled over the three.

**Milestone #365**, levels pooled, 360 tasks per condition:

5. At every condition, zero tasks solved by M and failed by H.
6. At each condition, H − M ≥ +12 net on the 120 continuity tasks.
7. **Cost**: H p95 ≤ 150 ms at each of the four conditions.

S2–S4 gated cost at 1.5 × A p95. A solved 2 of 1,440 task-conditions in S4, and
#365 sets an absolute bar for the candidate. S5 adopts that bar, decided here
before any S5 data. The H/A and H/M ratios are reported, not gated.

Descriptive only, no statistical superiority claim. Publish all cells and groups
regardless of the outcome.

## What changes the plan

- **H passes everything, links included:** H is the candidate for phase 2 of
  #365. Integrate it, isolated and behind a flag, and compare it with the real
  MCP route on the real write path. That comparison covers project/kind/limit/
  max_chars filters, account identity, untagged memories and how status
  records map to memory kinds. Still against RAG at equal budget. No production
  change from S5 itself.
- **Everything passes but the link rule fails:** S becomes the candidate if S
  passes gates 1–7. Its cost is read from P's timings on resolved tasks and H's
  on unresolved ones. Links leave the retrieval roadmap until the real fidelity
  of work checkpoints is measured, read-only.
- **H fails gate 1, 2 or 4 against L but not against P:** P's within-project
  order loses where L wins. Diagnose from the cells, with no tuning on this
  partition. The next protocol is about the within-project order at high
  density.
- **H fails against P:** the additions cost P more than they give. The fast P
  alone is the reference for phase 2, and the map and links stop.
- **Gate 3 or 5 fails (regressions):** diagnose, with no tuning on this
  partition, and preregister afresh.
- **Gate 6 fails:** no continuity gain over the real route, so no phase 2.
- **Accuracy passes, cost fails:** work only on the packer's cost, under the
  equality rule. No accuracy work.
- **Any safety, execution or equality failure:** no claims. Fix, then rerun on
  fresh seeds only.

## Not covered

- Real or untagged memories: S5's records carry project tags and a status
  layer from the generator.
- MCP filters, the write path, the remote views and guidelines, Teams and the
  vault.
- Live users and human adjudication.
- Link fidelity in real use.

These belong to phase 2 of #365 or later.
