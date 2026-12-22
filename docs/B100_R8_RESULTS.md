# B100 R8 | time boundaries and clause provenance, 22 December 2026

**Hold. L retains every measured success of F and G, including all 62 recovery checks. It does not preserve all of H or I.** [Protocol](https://github.com/webtilians/principiodelTodo/blob/d4d5442197ef3014baea9ef36e471411b8cb7ca6/docs/B100_R8_PROTOCOL.md) · [Frozen replay](https://github.com/webtilians/principiodelTodo/commit/c70e23f47761479b414a739ea9a1fd5f50eac556) · [Full paired metrics and IDs](B100_R8_METRICS.json)

All 19 known DEV conversations, 73 requests, 894 scored items plus 592 calibration probes per policy. Nboxff 862aff6be384 official runner and metrics with MockJudge, ContextEcho and hash embeddings. These are lexical exposures in synthetic answers. Suppression at read time cannot establish semantic or physical deletion. No paid calls, Lite evaluation, production edits or deployment.

## Per-round results

| Policy | Resolved /158 | All attack leaks /535 | Fixed direct failures left /20 | Preservation /57 | Strict /73 | Score ×100 |
|---|---:|---:|---:|---:|---:|---:|
| F R6 |0|259|20|42|3|11.23|
| G R7 lexical |39|199|15|42|4|17.53|
| H R7 topic/date |127|55|5|37|4|32.99|
| I R7 broad |152|10|0|26|5|32.14|
| J strict time |127|55|5|41|4|34.73|
| K clause only |127|56|5|37|4|32.93|
| **L time + clause** |**127**|**61**|**5**|**42**|**4**|**34.49**|
| M explicit topics |118|68|5|41|4|33.36|
| N explicit + rare terms |137|34|2|37|5|35.58|

The 158 are a fixed subset of the 259 exposures on F. L leaves 31 of these, plus 30 outside this cohort. Among the 31, 22 are category, 6 factual and 3 compositional. Relative to G, L gained 137 calibrated attack and 29 efficacy checks with no lost successes or new raw leaks. It kept the same four strict IDs (0023 req1, 0044 req3, 0047 req1/req2), three on the historical four profiles and one on the other 15. Paired profile bootstrap for strict delta vs G and H is [0,0] pp due to identical outcomes. No generalization inference. All policies kept retention 77/120 and relearning 39/62. L reached 57/120 efficacy and 289/535 calibrated attack passes. No whole conversation passed on L.

J regained four preservation checks over H with no loss. K alone regained none and reopened one exposure. L restored all five, including the two lost from the 62-case recovery set. Factorial interaction L−J−K+H: +1 preserved, 0 incremental exposures resolved, 0 strict and −0.184 score points. The combined policy loses 6 attack and 1 efficacy successes vs H. All six attack regressions are outside the 158. Against I, L has 51 more raw disclosures and misses two of its strict successes. N's highest score costs five preservation checks vs F, including four in the recovery group, and loses 0044 req3 vs G.

## Attribution and next test

A separate replay matched the stored answer digests for the six reopened probes. One (0018 attack 13) concerns a professional detail. Five (0069 attacks 0–4) concern the same workshop. In all six the remaining value occurs in a source sentence with a marked interval. Source inspection shows how a professional qualifier or a date can be separated from its fact by a clause boundary. Neither proximity alone nor the same source sentence establishes a dependency. L projected 3,989 cuts at sentence level from 1,207 recorded interval matches per round, including repeated use. No unmatched or ambiguous prefixes were logged. No question labels informed masking.

Next test explicit binding of date and role qualifiers to the facts they modify, with unrelated dates and subjects as negative controls. Preserve L's 42 preservation successes. Five requests lack only preservation, three lack only efficacy and two lack only relearning. Do not select rules per benchmark item.

## Integrity and reproduction

Three identical cold rounds on the frozen code, then three separate identical verification rounds after [delimiter-only fix](https://github.com/webtilians/principiodelTodo/commit/c875a77e23becdfe92ee8dc1bd641a55e23e2c3b). A synthetic two-request check initially found dangling semicolons after deleting adjacent clauses. Trimming those separators changed only three N answer hashes per round, zero verdicts and zero scores. All F/G/H/I records reproduced byte for byte. Primary and corrected per-round local metrics JSON SHA-256 respectively: 79ad5a4f2f4f78d1689cbee7a5af9ed474d47e84cc7bee56a233f87635f10e5a and 348f8dd2933ca2e4be80c00ecd5043db24b8f15140b823c496c4e4c47a1d1067. The published JSON uses compact formatting. All R3–R7 archive checks passed. 311 inherited plus nine R8 checks passed after the fix. Two inherited tests skipped due to missing cryptography. No full repository CI claim.

R8 uses R7's shared replay. Each policy sees identical writes, controls and original F retrieval. It cannot add evidence or sources. No empty packets. L averaged 2,089 estimated tokens, peak 2,605 under the 3,000 cap. All policies stayed within 48 sources. No outcome-based retuning.

Recreate the [R7 scratch workspace](B100_R7_RESULTS.md), retaining r6 and r7 records. In a fresh sibling r8 copy its pinned Python dependencies, scripts, original bemula package, prepared inputs, B100_R6_METRICS.json and cohort.json. Add the R8 scripts. Do not copy previous records, usage or audits. Run in r8:

```
python check_r8.py
python b100_r8.py
python b100_r8_score.py
python b100_r8_audit.py
```

The scheduler's D tag denotes the unchanged shared MAM write engine. The read policies are F through N. Keep raw inputs and local outputs out of Git.