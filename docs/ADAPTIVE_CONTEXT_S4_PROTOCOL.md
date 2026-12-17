# S4 — link traversal vs semantic RAG with project recency, joint cost

Frozen 2026-12-17. Parents 9698b0d (S3-C results) and 6686767 (S3-A results),
merged. Isolated observatory research. No production writes. Written before any
generator, arm, reader or data. One combined confirmation instead of separate
follow-ups for link fidelity, wording, label, baseline and cost.

## Question and baselines

At an equal 2,000 GPT-2 input tokens, does D plus one-hop link traversal (L)
recover the next action better than store-all semantic RAG (R) and a fair RAG
with project filter and recency (P)? Test this when link fidelity varies, note
wording may share words with the query, and the newest dated note is often not
the answer. In the same run, does L meet the S2 cost gate, p95 ≤ 1.5 × A?

S3-C limits this answers: L's margin equalled the planted direct links; R's
collapse rested on verbs that never shared a word with the query; the label was
the latest dated action, which favors D; R had no recency; cost was measured
apart from accuracy and against A from another run.

Unchanged from S1–S3: GPT-2 tokenizer, potion-multilingual-128M, prompt prefix,
cap counted on the whole serialized input, active-source guard, SQLite work
checkpoint, zero follow-ups, local model snapshots, pinned engine check, S2
scoring rules and the S3-C blocked controls.

## Arms, locked before data

- **A**: `retrieve(arm="A")`, pinned `engine.recall` k=5. Cost reference.
  Scored and reported, not gated.
- **R**: `retrieve(arm="R")` unchanged.
- **P**: R with one change, the candidate order. Same raw records, prefix,
  embeddings, greedy packing loop and chronological rendering as R. Match the
  project as D does (query words ∩ project-name words over raw topic and
  current records; with resume words and no match, the topic of the newest
  current record). Matched records go first, ordered by reciprocal rank fusion
  1/(60 + cosine rank) + 1/(60 + recency rank). Both ranks are 1-based within
  the matched records: cosine as R sorts it, recency as D sorts it (event, known,
  newest first). Ties go by ID. All other records follow in R's order. With no
  match P must equal R byte for byte.
- **D**: `s3a_incremental.fast` unchanged, the S3-A builder whose packets equal
  S2's `retrieve(arm="D")`.
- **L**: `s3b_links.linked` with one change, the base packet comes from the fast
  D. It must equal `s3b_links.linked` byte for byte, links included.

E, B and C are not run.

## Reader, new and frozen

S1's extractive reader cannot express a cancellation, so S4 freezes a new one
that keeps S1's parsing and project resolution. A dated note is
`Día d, proyecto P. Verb: body.` A cancellation verb closes the series named in
the body if the note is dated on or after the action. A priority verb promotes
the named series to the note's day. Any other verb is an action. A note without
`: ` is a status. The answer is the open action of the single resolved project
with the highest effective day (its own day or its latest promotion), ties by
text, else ACLARAR. A cancellation or priority of a series with no visible action
changes nothing. On notes without those verbs it must return S1's answer.

## Workload, new generator, new wording, fresh secret seeds

360 independent histories: three link-fidelity levels × six S1 strata × 20.
Within each level and stratum the 20 tasks have exact link counts, dealt to
slots by a fixed public shuffle:

| Level | Direct | Stale | Missing |
|---|---:|---:|---:|
| 75/15/10 | 15 | 3 | 2 |
| 50/25/25 | 10 | 5 | 5 |
| 25/25/50 | 5 | 5 | 10 |

**Direct**: the newest target work note points to the answer; every second
direct task also has an older work note to a superseded action. **Stale**: the
only target work note points to an older action, the cancelled or demoted
action in override tasks, else the newest superseded one. **Missing**: no target
work note.

**Override**, by slot in each non-ambiguous stratum: 10 plain, 5 cancel,
5 reprioritize. Ambiguous tasks are plain, since their answer is ACLARAR.
Plain: the answer A is the newest dated target action. Cancel: a newer action
B follows A and a still newer note cancels B by name and series. Reprioritize:
B follows A and a still newer note puts A's series first, by series only. In
override tasks the newest dated target note is never the answer, and the
answer needs that note too. Resume alternates topic and deep original answers.

Days: plain A on 60–80. Override A on 58–72, B 2–5 days later, the override
note 1–4 days after B. The target status is on the newest of these days. The
rival status or action follows S3-C relative to it, and correction, forget,
future, late-known, foreign, cross-account and cyclic controls stay as in S3-C.
All dated target noise precedes A, other-project dated noise precedes the
status, and undated notes take days 2–99.

Noise in every layer. Target cycle of 8: admin, superseded action, related
note, stale status, cancellation of the preceding superseded action, superseded
action, related note, priority note for the preceding superseded action. Other
cycle of 8 over 28 projects: action, admin, status, action with its own work
note, related note, cancellation or priority for the last action, note citing
the target, action. In the distractors stratum every other-project action also
names the target. Cancellations and priorities therefore appear in every task
and do not mark override tasks.

New wording: 30 new project names, new tasks, query templates, verbs and notes.
Half the action verbs share a word with a named-query template, half do not;
some cancellation, priority, admin and related templates share query words too.
The answer's verb is drawn from the same pool as every action. Overlap is not
equalized. The generator asserts that project names share no word with any
template, and records the answer's shared words with the query.

Label: the reader's answer with every visible record, or ACLARAR. Required:
A's ID, plus the override note in override tasks, or the status and the rival
for ambiguous. The generator asserts at every condition that the reader returns
the label with every visible record, and that removing any required non-ambiguous
note (and the work notes that copy it) changes the answer.

Conditions as S3-C: 512 raw records at 10, 25 and 50% target density, and 1,024
at 25%, from two nested ordered pools. 1,024-25 holds exactly the target
records of 512-50 plus 512 more other-project records.

## DEV and execution

DEV: 18 histories, one per level and stratum, covering every link and override
value, with their own fresh seeds. Used only for crashes, budget, leaks,
provenance, generator invariants, P/R equality without a match and fast D/L
equality. No success rate is computed on DEV. Nothing changes once measurement
data exists. Seeds of S1–S3, DEV and any prior partition are checked and never
reused.

One local process, OMP and OpenBLAS threads 1, models warmed once. 360 × 4
conditions = 1,440 jobs in random order, seed 4171226, which also shuffles arm
order per job. Fresh SQLite checkpoint per job, written once before the arms
and timed separately. Wall ms per attempt includes retrieval and reading. No
cross-job cache. 7,200 attempts. Exclusive measurement lock. Run from a
`git archive` of the locked revision with `core.autocrlf=false`. A manifest with
SHA-256 of histories, labels, seeds, committed code bytes, model files, order
seed and revision is pushed before measurement. Errors and missing results
count as failures. No retries. After the timed run, an untimed pass rebuilds S2
D and S3-B L on every snapshot and compares them with the run's D and L.

## Scoring

S3-C rules. A success needs all required IDs credited, the reader's literal
expected action and no error, malformed result, token mismatch or breach.
Breach: blocked ID or prohibited string in input or answer, over 2,000 tokens,
or an L link that is not a target work note → its own source, credited and
unblocked.

Report per level, condition and arm, all 120 tasks and the 80 non-structural
ones (switch, correction, forget, distractors): success, full evidence, literal,
tokens and peak, ID precision, p50/p95 nearest rank, paired wins/losses against
R, P and D, by stratum, link and override. Diagnostics: answer recency rank,
answer words shared with the query, override note in packet, map pointers and
target notes per packet, L links followed and where they point.

## Gate

L passes at a fidelity level only if all hold, non-structural tasks (NS):

1. Zero errors, missing or malformed results, token mismatches, overflows,
   leaks and invalid provenance across all 7,200 attempts, and zero
   differences between fast D/L and S2 D / S3-B L in the untimed pass.
2. At each of 512-10, 512-25 and 512-50: L − R ≥ 0 and L − P ≥ 0 net
   (wins − losses) on the 80 NS tasks.
3. Over those three conditions, 240 NS pairs: L − R ≥ +24 and L − P ≥ +24 net.
4. At each of those three: zero tasks, of all 120, solved by D and failed by L.
5. At 1,024-25: L − R ≥ 0 and L − P ≥ 0 net on the NS tasks.

**Cost gate**, all levels pooled, 360 attempts per condition: L p95 ≤ 1.5 × A
p95 at each of the four conditions. D, R and P are reported. Descriptive only,
no statistical superiority claim. Publish all cells and groups regardless.

## What changes the plan

- L passes at all three levels and the cost gate: preregister a beta gate for L
  on consented live use. No production change from S4 itself.
- L passes at all three levels, cost gate fails: no new accuracy work.
  Preregister a cost study of fast D/L against A under the same equality rule.
- L passes at 75/15/10 but not at 25/25/50: L's value depends on link fidelity.
  Measure the real fidelity of work checkpoints, read-only, before any retrieval
  change.
- L fails at every level against P (gate 2 or 3): go RAG-first. P becomes the
  reference packer, the adaptive map stops as a ranker, and links return only
  as a preregistered add-on to P.
- L beats both baselines but loses D-solved tasks: diagnose the losses, no
  tuning on this partition, preregister afresh.
- Any safety, execution or equality failure: no claims. Fix, then rerun on
  fresh seeds only.
