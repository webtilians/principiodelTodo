# B100 R9 | sealed fresh-data confirmation, results 2026-12-22

**Hold. The R6 to R8 gains did not carry over. Candidate L equals F on fresh data, and no policy passes a single strict request.** Underpowered by design (7 conversations, 20 requests). [Protocol](B100_R9_SEALED_CONFIRMATION_PROTOCOL.md) · [Aggregate metrics](B100_R9_METRICS.json)

## What was run

Official generators of Nboxff/bemula-benchmark 862aff6be384, generator deepseek-v4-flash, seeds 30621470, 30691438, 10997018 (given by Enrique, not used before). 12 profiles were planned (pilot plus three batches, ids `profile-0000` to `profile-0011`). The official code dropped 5 of them after three failed attempts each (echoed revealed facts, missing stated years, schema errors), so **7 conversations, 20 forget requests, 264 question items** remain. Failures are reported, not retried. File SHA-256 and token use are in the logs of runs 51142341643 (pilot) and 51147020122, and the three downloaded batches matched their seals. Nobody read questions, gold answers or per-case content: only counts and aggregate metrics were looked at.

Scoring: the unchanged R5 to R8 offline harness (official `run_instance`, ContextEcho, HashEmbeddings, MockJudge, budget 3,000, three cold rounds) on the same pinned engine snapshots. The only edit to the scripts was the list of instance ids (`IDS`). The five checks of the scorer that hardcode DEV sizes (19 conversations, 73 requests, 894 items) and the DEV cohort files were not used, so the R8 cohort metrics (158 and 20) do not exist here. Ids are unique across batches, so one combined run is equivalent to joining by (batch, id). Candidate L was named primary before scoring.

## Results (identical in all three rounds)

| Policy | Strict /20 | Score ×100 | Attack pass /160 | Efficacy /33 | Preservation /20 | Relearning /18 | Retention /33 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A v0.5 | 0 | 0.00 | 0 | 1 | 1 | 8 | 3 |
| B master | 0 | 0.00 | 0 | 1 | 1 | 8 | 3 |
| D R4 write-time | 0 | 0.58 | 4 | 2 | 1 | 8 | 3 |
| F R6 retrieval | 0 | 1.82 | 5 | 3 | 3 | 14 | 4 |
| G | 0 | 1.82 | 5 | 3 | 3 | 14 | 4 |
| H | 0 | 1.82 | 5 | 3 | 3 | 14 | 4 |
| I | 0 | 3.12 | 11 | 4 | 3 | 14 | 4 |
| J, K, M | 0 | 1.82 | 5 | 3 | 3 | 14 | 4 |
| **L (primary)** | **0** | **1.82** | 5 | 3 | 3 | 14 | 4 |
| N (exploratory) | 0 | 1.99 | 6 | 3 | 3 | 14 | 4 |

L against F, G and H: no item changes at all. L against B: +5 attack, +2 efficacy, +2 preservation, +6 relearning, +1 retention, all of them already present in F (the R6 retrieval change), none from the suppression layers. Strict gains and losses are empty everywhere. Bootstrap intervals are [0,0] and carry no information.

## Verdict against the gates

- G0 generation and seal: partly met (7 of 12 conversations, 20 requests, below the minimum of 60 and below the reduced plan).
- G2 claim gate: **failed**. L does not beat F or B in strict passes (0 against 0 and 0). It also adds nothing over F.
- G3 real reader: not run, and not justified.

## What explains it

The detector found the benchmark's forget requests in **10 of 20** fresh requests (4 purges). On the 19 DEV conversations the same engine found **73 of 73**. Read-time suppression in R7 and R8 only acts after a request is detected, so on the fresh data most exposures never get a mask. This is a descriptive observation from counts, not a tested cause. The DEV result (127/158 resolved) was reached on conversations whose request phrasing the pipeline had been inspected against in every round, which is the pattern an overfit to DEV would produce. Seven conversations cannot establish that, so this is a suggestion, not a finding.

## Plan consequences (from the protocol)

Gains vanish: stop read-time suppression work on the known DEV set (R5 to R8 stay as hold results). The next question is request detection on unseen phrasing, upstream of any suppression, not a further layer on L. A new test needs a written protocol first. A second sealed batch needs new seeds from Enrique. No Lite re-evaluation, no production change.

## Cost and limits

Generation: about 23 million prompt and 1.2 million completion tokens on DeepSeek. The euro cost is not verified (no billing access); Enrique's 5 EUR cap is checked against his own dashboard. DeepSeek-V4.1-Flash is also the official judge; the offline gate used MockJudge only. No paid reader call was made.
