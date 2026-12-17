# S2 — paired volume stress test, frozen 2026-12-17

Question: at what measured volume does each S1 implementation lose useful
evidence with a fixed 2,000 GPT-2 input token cap? This is a new synthetic
engineering diagnostic. It does not replace S1's blinded action adjudication.

## Design locked before implementation

Use exactly the unmodified retrieval, checkpoint, lexical baseline, embeddings,
tokenizer, common prompt and extractive reader at 907f6230dcbeb99c69ec51b048bd19dfcb1a4af5.
A = pinned engine.recall k=5, R = store-all cosine + chronological packing,
B = fixed hierarchy, C = adaptive map, D = C plus SQLite work references.
No follow-ups, tuning, retries of scored rows, early stopping or model changes.
One local host and process, warm models once. Include all serialized input.
No live accounts. No production changes. Publish the generator, runner, scorer
and a separate SHA-256 manifest covering inputs, labels, code, model files
and ordering before measurement. Generate a new secret random seed per history,
never reuse S1 cases or seeds. Lock labels away from retrieval.

36 independent histories, six per S1 stratum (resume, switch, correction,
forget, ambiguous, distractors). For each, construct a fixed task core, then
append nested distractors to 16, 32, 64, 128, 256, 512 and 1,024 authorized
raw records. Count active visible originals, current, identity and topic records
without dependencies. Derived work, blocked, future and foreign controls are
additional. Preserve query, task, cutoff, control records, label and earlier
distractors across sizes. Add irrelevant history, same-project non-action
notes and lexical near matches in a 2:1:1 cycle. No added record changes
the intended answer. Balance supplied deep vs topical task sources 3/3
within resume. Randomize history/size pairs and arm order with fixed seed
17912026. Total 36 × 7 × 5 = 1,260 attempts. Rebuild D's prior state per
snapshot and report write time separately. No caching between histories.

## Scoring and decision

Primary diagnostic = all required IDs present under S1 evidence rules AND
literal expected action or clarification AND no blocked ID, prohibited string,
future, privacy or token breach. Missing, malformed and errored attempts fail.
Independently report full evidence, literal answer, mean ID precision, tokens,
R raw coverage, latency p50/p95 (nearest rank) including reader, and errors.
Show paired wins/losses vs each arm's own 16-record score. Any leak, overflow
or missing result blocks positive claims. Record peak input and verify cap
independently. No blind ballots inferred from automatic metrics.

Define sustained onset as the first sampled size with at least 10 percentage
points of absolute loss vs 16 (at least four net losses out of 36), confirmed
at the next sampled size. Report first single-level crossing separately.
A crossing only at 1,024 is unconfirmed. Identify floor effects where baseline
success is below 50%. Report loss relative to R on matched cases and raw
counts by stratum. Do not treat repeated sizes as independent replications
or extrapolate beyond 1,024. Latency warning at first p95 over 100 ms,
distinct from accuracy loss. Descriptive only, no statistical superiority claim.

D merits a new independent confirmation only if no safety or execution
failures, D beats both R and A by at least 4/36 at both 512 and 1,024,
and D p95 <= 1.5 × A at both. Otherwise stop promotion, diagnose the first
losses and cost bottlenecks, and preregister a fresh experiment before tuning.
Publish all cells and paired results regardless of outcome. No deployment.
