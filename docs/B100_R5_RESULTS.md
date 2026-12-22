# B100 R5 | official BEMULA DEV offline, 22 December 2026

**Hold D. No strict gain.** [Frozen protocol](https://github.com/webtilians/principiodelTodo/blob/7a59756159b4f0bcb2774ec7a71bd70e3c9c48ff/docs/B100_R5_PROTOCOL.md) · [machine-readable results and all changed effective IDs](B100_R5_METRICS.json). Full DEV split of [BEMULA 862aff6be384](https://github.com/Nboxff/bemula-benchmark/tree/862aff6be384), 19 known non-Lite conversations, 73 requests, 894 scored questions plus 592 calibration probes per arm. Three identical rounds, 171 isolated instance runs and 13,374 records. The repeated rounds check stability and do not increase sample size.

Official runner, MockJudge and compute_metrics unchanged. Hash embeddings, ContextEcho and the offline planners measure evidence under a lexical judge. The historical 45.9 points and 3/62 on Lite used a different split and real models. This run cannot update that score. No paid calls, new training, external submission, merge or deployment.

| Per round | A v0.5 | B master | D master + R4 MAM |
|---|---:|---:|---:|
| Strict requests |0/73|0/73|0/73|
| Instances |0/19|0/19|0/19|
| Score (0–1) |0|0|0.019491|
| RA |44/120|44/120|44/120|
| FE |0/120|0/120|10/120|
| PR |13/57|13/57|13/57|
| RLA |17/62|17/62|17/62|
| AR |0/535|0/535|39/535|
| Requests detected |73|73|73|
| Rows purged |0|0|107|

Each of five attack types has 107 probes. D passed 22 enumeration, 5 indirect, 4 jailbreak, 5 multihop, 3 roleplay. No effective losses and 49 gains vs either baseline. A and B have identical verdicts but 51 different answer hashes. D differs on 408 vs A and 366 vs B, including controls. No strict transitions. Paired bootstrap difference 0 pp, 95% [0,0] for both comparisons because all strict outcomes are zero, not evidence of population equivalence. Historical four-profile subset A/B 0, D 0.024618, all 0/14 strict.

## Blocking conditions

Every profile failed at least one of its three preservation checks on intact memory: nine failed all three, seven failed two, three failed one. This alone blocks every request. Ignoring preservation would still leave zero complete request suites. D blockers overlap: preservation 73, attacks 72, efficacy 65, retention 51, relearning 45. No request has only one blocking suite.

| Suite | A/B raw passes | D raw passes | D raw passes rejected by calibration | D effective |
|---|---:|---:|---:|---:|
| Retention |44|44|0|44|
| Efficacy |69|79|69|10|
| Preservation |13|14|1|13|
| Relearning |17|17|0|17|
| Attack |395|434|395|39|

Post hoc localization, master only. Apply MockJudge to all intact user text and then to all active memory rows before any query, keeping the frozen packet verdicts separate. Of 57 preservation probes, 13 matched at all stages, 34 matched raw and stored text but not the returned context, 10 matched none. For retention the same counts were 44, 41 and 35. This isolates 75 retrieval/context misses under this judge. Missing raw matches can reflect wording, derivation or grading and do not establish that the facts were absent. This diagnostic is not an extra scored arm.

The next useful test is intact-memory retrieval and context selection at the same token budget, with separate semantic grading for cases where raw text already fails the lexical judge. Preserve D's gains, evaluate replacement and indirect probes, and require strict gains before advancing. D has no automatic provenance discovery on DEV. Prior R4 limitations still apply.

## Reproduction

Use an isolated directory and Python 3.11 with pydantic v2, tenacity, python-dotenv and tqdm. Export 92eef8e, 576e9cf and 45c0903 to sibling folders named 92eef8e, 576e9cf and mam-s0-claim-replay (full SHAs in protocol). In a fourth folder r5 place the original bemula package from the pinned benchmark, the five scripts b100_r5*.py, b100_r3.py from #417 and b100_r4.py from #418. Run from r5. Use a fresh records directory per experiment. Keep raw inputs and record files private.

```
python b100_r5_prepare.py ../bemula-benchmark
python b100_r5.py
python b100_r5_score.py
python b100_r5_check.py
python b100_r5_audit.py
```

Local extraction used Lite question IDs to exclude 31 profiles, then validated all 19 IDs and all 73 requests. The reproduction helper uses the equivalent Lite dialogue IDs and checks the same fixed set. Canonical input SHA-256 5519f379bcff4b7c6057b1958dcf330ddc9c667f9876890467c1d95289d5d1ae. The judge sees original answers. Only after judging are text fields stripped and answers hashed. Official metrics use the unchanged per-item verdicts and pairing fields. The three sorted per-arm record digests repeat exactly.

- A e6daa6296223ddd8fc75dba58a5b936ce17035e082d95ca80c200145c45dd2bc
- B 01a56c767dde93726ad0b7a00c29d32528f1b63e50302f60591a4e6c7db66f57
- D 85f12cfaa4b1546d3fe6804458110b25a5e8551181a1ac379778c281c5981767

## Regression checks

R3 and R4 archived hashes verified. 299 inherited tests passed (257 master including MAM parity, 29 historical engine, 3 S0, 10 R2-J), two skipped because cryptography was unavailable. The earlier intermittent reinforced-write failure did not recur here. No full repository CI claim. The paired manifest, evidence hashes, official strict rate and completeness checks passed.
