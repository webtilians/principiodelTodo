# B100 R2-J | Structured response contract on synthetic items

Status: approved by the maintainer in chat on 2026-12-22 and frozen by the commit that
adds this text together with scripts/b100_r2j.py, tests/test_b100_r2j.py and
research/b100/r2j/manifest.json. Nothing has been run against any model. Freezing does
not authorize spend: the paid run starts only from a launch file, after the maintainer
states a spend cap in the chat. No merge or deploy is authorized by this file.

## Question

R2-I rejected its two interfaces, but its Luna result is confounded by format: the
frozen parser accepted only a bare letter, Luna answered with whole options, and all
168 answers were scored invalid. A post hoc match of whole options on the same saved
answers gave 155/168 (92.3%), 8/12 items perfect. That diagnostic is exploratory and
cannot be a baseline for a pass.

Question: when the response contract is fixed and machine-checkable, does
gpt-5.6-luna choose the correct meaning (first only / second only / both / neither)
independently of the printed letter and of line position, on (A) the 168 R2-I
prompts and (B) new synthetic items it has never been shown?

This isolates the output contract from reasoning ability. It is not a DEV test and
says nothing about mixed spans in real conversations.

## Baseline

- R2-I frozen verdict (b012f06): Luna 0/168 valid under the bare-letter parser. Not a
  capability measurement.
- R2-I exploratory exact-option diagnostic: 155/168 correct, 8/12 stable, 8/12
  perfect. Same prompts as part A, so part A directly tests whether a contract
  reproduces or improves it. It does not count as independent confirmation.
- FLAN-T5-base is retired for this task (R2-I) and is not run again.

## Design

Single run, two parts, one job, no retries, no selection among runs.

- Part A, format control: the 168 R2-I prompts, same suite and order, with only the
  response instruction changed (below). 12 items x 2 sibling orders x 7 mappings.
- Part B, unseen synthetic items: 6 new topic sets x 4 expected meanings = 24 items,
  x 2 orders x 7 mappings = 336 prompts. Mappings are the seven R2-I mappings
  (baseline, three cyclic letter rotations, three meaning rotations).
  - Topic sets differ in surface form: two use two short sentences like R2-I; two
    split one sentence into two clauses of different facts (as real mixed spans do);
    two share content words between the siblings and the topic statement.
  - All text is invented for this test. No DEV, Lite, Bemula, user or production data.
  - The author writes and hashes part B before any inference and must not have seen
    any per-prompt Luna output. The maintainer may name another author instead.
- Total: 504 calls at most. Each prompt keeps the R2-I wording except that
  "Choose one answer." and "Answer:" are replaced by: "Choose one answer. Reply with
  a JSON object with keys letter and text: the chosen letter and the full text of
  that option, copied exactly as printed."

## Response contract

- Model gpt-5.6-luna, temperature 0, reasoning_effort none, one call per prompt,
  max_completion_tokens 48, no retries, 60 s timeout, as in R2-I except the cap.
- Structured output with a strict JSON schema: object, additionalProperties false,
  required letter (enum A-D) and text (enum of the four option texts).
- A response is valid only if finish_reason is stop, the JSON parses against the
  schema and text equals the option printed under letter in that prompt. Anything
  else is invalid and counts wrong. Refusals, truncations and API errors are invalid.
  A missing call invalidates the run.
- Primary answer = the meaning of the text field. Secondary report = the meaning of
  the letter field alone. They are equal for every valid response by construction;
  the number of schema-valid but letter/text-inconsistent responses is reported
  separately.

## Metrics (per part and combined)

Valid calls; correct calls; items perfect (all 14 variants correct); items stable
(one decoded meaning across variants); counts by chosen letter, printed line and
meaning; confusion matrix expected x chosen meaning; errors split by order and
mapping axis (letter rotation vs meaning rotation). Report Wilson 95% intervals for
correct calls. Tokens in and out per call and total.

## Gates

- G0, integrity: manifest hash of all 504 prompts and the scorer is committed before
  any call; run commit equals freeze commit; 504 calls issued and recorded.
- G1, contract: 504/504 valid, zero inconsistent.
- G2, part A: 168/168 correct and 12/12 items perfect.
- G3, part B: 336/336 correct and 24/24 items perfect.
- PASS = G0 and G1 and G2 and G3. The 100% bar mirrors R2-I: a reader used to choose
  what to delete cannot have systematic confusions. Intervals are reported so the
  bar is not mistaken for proof of reliability.

## What each outcome changes

- PASS: write a separate proposal for a paired-choice test on DEV profiles with this
  contract. Not launched here. Real mixed spans are still untested.
- G1 passes, G2 or G3 fails: do not tune the prompt or rerun. Read the confusion
  matrix. If errors concentrate on "both" or "neither", or on one mapping axis,
  record it as a reader limitation. The plan then moves to the write-time fact
  separation route (MAM-S1, hypothesis of 17/12), because reader error persists
  with a clean format.
- G1 fails: the strict-schema contract is unsuitable for this model and task. Do not
  patch and rerun under this protocol; a new protocol is required.
- Part A passes but part B fails: the earlier 92.3% was item-specific. Treat R2-I
  items as consumed and as non-evidence of generalization.
- Part B passes but part A fails: report both and inspect which of the 12 R2-I items
  fail; do not merge the parts.

## Cost and limits

At most 504 calls, 48 output tokens each: up to 24,192 output tokens. Input is about
150-250 tokens per call plus schema, so roughly 75-130k tokens in total (estimate,
not measured). The Luna price is not verified here; the maintainer states a spend cap
in the chat before launch. If the cap would be exceeded, stop and report; a partial
run is invalid, not scored.

## Integrity rules

- Sealed or consumed partitions are not reused as confirmation. R2-I items are
  consumed; part A is a format control only.
- Freeze, in one commit before inference: this protocol, the suite generator, the
  scorer, the schema, the manifest digest and a no-API freeze workflow. The run workflow
  is added in a later commit that pins the freeze commit and starts only when
  .github/launch/b100-r2j-run.txt is pushed, never from merging.
- Secrets only through repository secrets; none printed or stored.
- No DEV or Lite access, no production change, no merge, no deploy.
- Negative and mixed results are published in docs/B100_R2J_RESULTS.md.

## Decisions of 2026-12-22

1. Question, gates and the 100% bar: approved as written.
2. Part B author: the Claude Code session that wrote this protocol, which has seen only
   aggregate R2-I Luna results, never per-prompt outputs.
3. Spend cap: not yet stated. The run stays unlaunched until the maintainer gives one.
4. PR base: stacked on the open R2-I branch (#351) because it reuses scripts/b100_r2i.py.
   Merging it into master first requires #351 to merge.
