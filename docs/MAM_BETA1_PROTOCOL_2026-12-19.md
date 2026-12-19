# MAM-BETA-1 | S1.16-D in shadow mode beside the current memory

Frozen before any code of this beta was written. Task 2320dece in the INFINITO queue. Machine-readable twin:
[MAM_BETA1_MANIFEST_2026-12-19.json](MAM_BETA1_MANIFEST_2026-12-19.json). Changing anything below after the first
measurement voids the measurement; a change needs a new dated protocol.

## Question

Does S1.16-D, fed the same writes as the current memory, in the same order and within the same context budget,
(W) keep a correct, source-bound state of what was written and (R) give a better answer to "what is this detail
attached to now?" than what recall returns, with zero visible effect, zero leaks and bounded cost?

W and R are scored separately. A synthetic result is never reported as a real one, and no result of this beta is
an improvement claim for the product: AGENTS.md asks for a comparison at equal token budget on data not used to tune
the change, and only the blind real-data review (section Pilot) can provide it.

## What is compared

**Current flow (baseline).** `AgentMemory` at master `138981c`: `remember` → secret filter → forget-request
detector → question gate (`_remember_for_work`) or `engine.process` → `SQLiteCognitiveMemoryStore.add` (exact
duplicate reinforced, exclusive fact superseded); `recall` → `_active` (project, kind) → every memory up to 150,
otherwise the top 20 by the ranker or the hashed search → one line per memory. `remember_many` and `forget(keep=…)`
go through `remember`.

**S1.16-D.** Arm D of PR #388 at `e2e4b4b` (frozen source `7761cf7`, scripts identical): extraction with the S1.8
prompt (cap 768), then per message a deterministic route (topic hold, direct binding of a unique explicit relation,
pre-validation for simple residual cases, post-validation after the model for competing topics or options), the
S1.10 decision prompt (cap 256), provenance by turn, candidate, quote and offsets, and pending alternatives on
conflict. Results that define it: 3,647/3,846 over three passes, 78/78 direct decisions, 6/12 complete mixed
histories, synthetic data only.

**Not incorporated.** S1.17 (#390, `835cbfb`): diagnostic only; it failed stability and provenance with overlapping
names (Tienda Mar / Tienda Mar Este). S1.18: Codex, separately. No other part of the experimental chain is merged:
the beta carries an isolated, standard-library transcription of the functions D executes, and no case bank, label or
fixture of the chain is imported by `src/`.

## Implementation constraints (part of the protocol)

1. Flag `INFINITO_MAM_BETA1=shadow`, off by default. On the server it also needs the account in
   `INFINITO_MAM_BETA1_ACCOUNTS` (opt-in, Enrique only). It is attached only to personal account memories: never to
   Teams spaces, private-address people, workers or device-only routes.
2. The tap runs after every existing filter: it sees only a record the store has just written. It copies the record
   into a bounded in-process queue and returns; a full queue drops the copy and counts it. A failure inside the
   shadow is counted, never raised.
3. Nothing the tools answer, rank, store, index, supersede or delete changes. No tool returns shadow data.
4. The shadow store lives in process memory only: no file, no log line with content, ids, queries or quotes. Entries
   expire after 24 h, on flag off, on process exit and on `purge()`.
5. Forget: when the store deletes memories, every shadow state derived from any of them is dropped before the
   delete call returns. Deleting an account's memory drops its scope.
6. Provider: none by default, which records an abstention for every decision that needs a model. A provider is
   only an in-process callable set by an operator; no network client is shipped. Sending private memory to a third
   party needs Enrique's explicit authorization naming provider, model and daily cap.
7. Budgets per process: queue 256 items; 8 turns per tracked state; 4 open states per session; 64 sessions per
   scope; 200 model calls and 150,000 tokens per day (both 0 without a provider); 2 s per decision. Exceeding any of
   them is an abstention with its reason.

## Population, order and sessions (real shadow)

- Included: each new active record written through `AgentMemory.remember` (MCP `remember`, each `remember_many`
  item, `forget` keep statements, the memory page) on an opted-in scope.
- Excluded: refused statements; reinforcements of an existing record (created before the call); records with
  `photo`, `origin`, `event`, `device_observation` or `people_schema`; Teams; anything written by `store.add`
  outside `remember`.
- Order: arrival order in the process, one FIFO worker. A decision uses only the messages before it.
- Session: same scope, same app (`author`, or `local`) and same project tag, with less than 30 min between
  included writes. People, projects and sessions never share a state.
- A message that the extraction validates opens a tracked state (its turn 0); every later message of the session is
  one turn for each open state.

## Measurements

**Implementation parity (gate before anything else).**
- P1, differential: the transcription and the #388 code, loaded from git and checked against the SHA-256 values of
  the manifest, run the same synthetic panels with the same deterministic stub model. Prompts (by digest), routes,
  journals, proofs and invalid outputs must be identical, 100%.
- P2, archive: the 14 `trial16-*` archives (3 passes each) replayed with the transcription in place of the #388
  router must rebuild every archived run exactly: 1,282 keys × 3 passes, 3,647/3,846 for D, 78/78 direct, same
  calls and tokens. These archives are synthetic. Needs the artifacts listed in the manifest.

**Inherited regressions.** P2 is the regression run: 1,282 × 3 must be identical. No real data exists in it.

**Offline comparison (synthetic, panels `multi`, `single` and `dual`).** Identical inputs in the same order, one
conversation per project tag, D answers from the archive (no new model calls):
- W, current flow: share of messages kept as active memories; messages refused by the gate; wrong supersessions;
  "may disagree" notes. W, D: correct state per turn (the S1.16 check), unsupported proofs, changed origins on
  asides, false associations (bound to a wrong event), pending alternatives kept on conflict, abstentions.
- R, at each turn, question = the tracked detail, budget 2,000 tokens (`adaptive_context.PRETOKEN` lower bound):
  current flow: recall@1/3/5 of the message holding the current gold evidence, by search order within the
  conversation; distractors (messages naming another candidate) inside the budget; D: its answer (proof or pending)
  in the same line format, correct binding, correct abstention when gold is none, false association.
- An answer-level comparison of the current flow (a model reading the recall packet) needs a provider and is not
  run without authorization; it is reported as blocked.

**Shadow overhead and safety (tests and local measurement).** Request-path cost of the tap, p95 over 1,000
writes; queue drops; outputs and stored rows byte-identical with the flag on and off; logs and aggregate export
free of content; purge and expiry; Teams and other accounts never attached.

**Pilot (local or server, opt-in, Enrique only; prepared, not run by this task).** Aggregates only: included
writes, sessions, extraction attempts and coverage (validated/attempted), routes, holds, direct decisions,
conflicts and pending, abstentions by reason, provenance integrity, stability (replay of recorded answers), calls,
tokens, worker latency p95. Blind review: every disagreement between D's answer and the current-flow proxy (the
latest memory of the session naming the detail) and a random sample of agreements (20%, at least 10), arms hidden
and shuffled, reviewed by Enrique on Enrique's own data. Cases with corrections, references, simultaneous subjects and
compound names are reported separately.

## Gates

Safety, all mandatory; one failure switches the beta off and stops everything else:
- G0 flag off: no thread, queue or state is created and tool outputs equal master's.
- G1 zero visible effect: with the flag on, every tool output and every stored row is byte-identical.
- G2 zero leaks: no content, query, id or quote in logs, exceptions or the aggregate; no disk writes; no network.
- G3 forget: derived shadow state is gone before `purge` returns; flag off or account removal empties the scope.
- G4 bounded: a full queue never blocks a write; tap p95 ≤ 2 ms on Enrique's PC over 1,000 writes.

Parity: P1 = 100% and, before any pilot, P2 = 100%. Otherwise the transcription is wrong and no result is reported.

Evidence to recommend a visible beta (never automatic; the flag stays off by default in every case): all of the
above; at least 30 real tracked states; in the blind review, D wins more cases than it loses against the proxy,
with at most one loss, no unsupported proof and no false association; recorded replays reproduce 100% of decisions.

## What would change the plan

- Extraction validates in under 5% of real sessions: the S1.16 state (one inventory, one detail) does not fit real
  writes. Stop this line and report; the next step would be extraction that discovers subjects, outside this task.
- Any safety gate fails: switch off and fix before any measurement.
- P1 or P2 fails: fix the transcription; report nothing measured with it.
- No provider is authorized: the pilot measures volumes, sessions, overhead and safety only, and every decision is
  an abstention. That is a result, not a failure, and it is reported as such.
