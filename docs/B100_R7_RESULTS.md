# B100 R7 | scoped retrieval, 22 December 2026

**Hold all three candidates.** [Frozen protocol](https://github.com/webtilians/principiodelTodo/blob/1386bf230a791282fd5956989b2ea2ffcab49c39/docs/B100_R7_PROTOCOL.md) · [locked matching rules](https://github.com/webtilians/principiodelTodo/blob/d73511fffbb28bbbafb8cb1803659be560a32941/scripts/b100_r7_scope.py) · [paired metrics and IDs](B100_R7_METRICS.json). No candidate removed every incremental disclosure while preserving all R6 successes. G is the best lossless diagnostic reference. Keep original R6 available.

## DEV outcomes per round

19 profiles, 73 requests, 894 scored questions plus 592 calibration probes per policy. Three identical rounds. R6 F record hashes matched byte for byte. All arms used the same 73 detections and 107 purged rows. Official BEMULA 862aff6be384 offline with MockJudge, ContextEcho and hash embeddings. These are lexical disclosures in synthetic benchmark answers. Repeated probes can concern one fact. No detection of a value does not establish semantic or physical deletion.

| Metric | R6 F | G lexical | H topic/date | I broad |
|---|---:|---:|---:|---:|
| Fixed cohort resolved /158 |0|39|127|152|
| Fixed cohort remaining |158|119|31|6|
| All raw attack leaks /535 |259|199|55|10|
| New attack leaks vs F |0|0|0|0|
| R6 direct failures resolved /20 |0|5|15|20|
| Strict requests /73 |3|4|4|5|
| Complete profiles /19 |0|0|0|1|
| BEMULA score ×100 |11.23|17.53|32.99|32.14|
| Retention /120 |77|77|77|77|
| Efficacy /120 |19|28|58|68|
| Preservation /57 |42|42|37|26|
| Relearning /62 |39|39|39|39|
| Conditioned attack passes /535 |92|152|295|340|
| Effective gains / losses vs F |0/0|69/0|242/5|297/16|
| R6 recovered cases retained after applicable checks /62 |62|62|60|50|
| Mean estimated tokens |2159|2150|2020|1936|
| Peak estimated tokens |2607|2607|2605|2605|

Every intact control answer hash matched F, including all 33 retention and 29 preservation recoveries. Post-forget, G kept all 29 preservation recoveries, H kept 27, I kept 17. No empty packets or overruns. No strict losses. G/H gained 0044 req3, I gained 0047 req0 and 0078 req1. Historical four strict passes were 3/14, 3/14, 3/14 and 4/14 respectively. Others were 0/59, 1/59, 1/59 and 1/59. Paired profile bootstrap 95% interval on strict percentage-point change vs F: G and H [0,4.35], I [0,7.25]. No independent confirmation.

## Failure analysis

G left 81 semantic category, 26 temporal, six factual and six compositional exposures. H left 22 semantic category, six factual and three compositional. All six remaining incremental leaks on I involve two category requests: 0003 f02 (shopping routine, two probes) and 0067 f34 (graduation, four probes). A post hoc replay verified original answer digests and located one directly leaking context item per probe for the former and two for the latter. Four additional leaks predate the incremental cohort. No residual values were used to change the rules.

The five H and sixteen I losses are all preservation failures. Isolating one request mask at a time reproduced four of five H losses with temporal requests alone, including one also reproduced with a category request. The fifth was reproduced by a compositional request. Date matching is not a hard boundary on the topic rule, so a dated request can suppress events outside the period. I also applies a broad activity pattern whenever a family is activated. Next isolate date constraints from topic inference and resolve provenance at clause level. Do not expand deny lists from missed DEV examples.

## Boundaries and reproduction

These masks apply only at read time. They keep temporary sentence matches by current source ID in RAM, do not persist across restarts and do not guarantee coverage of later copies. No production modification, paid calls or Lite scoring. Prior R3/R4/R5 hashes, canonical data fingerprint and R6 metrics verified. 299 inherited engine/benchmark tests, five R6 checks and seven R7 checks passed. Two inherited tests skipped because cryptography was unavailable. No full CI claim.

Recreate #420 as documented in [R6 results](B100_R6_RESULTS.md). Keep r6/records intact. Create sibling r7 with the same input JSON files, questions.jsonl, cohort.json, bemula package and pinned scripts as r6. Copy B100_R6_METRICS.json from docs and b100_r7*.py and check_r7.py from scripts into r7. Use fresh output directories. From r7 run:

```
python check_r7.py
python b100_r7.py
python b100_r7_score.py
python b100_r7_audit.py
```

The runner uses D as its internal job label for the shared write engine. F/G/H/I are the four actual read policies. Each replay checks every observed event and query before official judging. The scorer loads the archived 158 and 20 IDs only after execution. Results include all strict and item transitions, per-round record digests and token usage.