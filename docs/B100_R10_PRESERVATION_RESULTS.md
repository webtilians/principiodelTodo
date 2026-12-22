# B100 R10 | Detection and preservation diagnostics

**Hold.** No production change. Independent reproduction of [#425](https://github.com/webtilians/principiodelTodo/pull/425) C0/C1 at 43beb6b on master ddf2dce, plus authored stress controls and a separate storage experiment. No access to new R10 sealed items. [Protocol](B100_R10_PRESERVATION_PROTOCOL.md) frozen at 5e0d95c. [Engine check](B100_R10_ENGINE_CHECK.md) and [ordering diagnostic](B100_R10_WRITE_ORDER.md) separately frozen after seeing the preceding diagnostic. [Outcomes](B100_R10_PRESERVATION_METRICS.json) use bit order C0, C1, C1g. Three cold repeats agree for the companion probes. All improvements here are in-sample.

## Detection

| Check | C0 | C1 | C1g |
|---|---:|---:|---:|
| DEV recall | 73/73 | 73/73 | 73/73 |
| Consumed R9 recall | 10/20 | 17/20 | 17/20 |
| False positives, known ordinary turns | 0/16486 | 0/16486 | 0/16486 |
| Authored positives | 7/14 | 12/14 | 13/14 |
| Authored false positives | 4/22 | 14/22 | 8/22 |
| Ambiguous triggers, unscored | 0/4 | 2/4 | 2/4 |

C0 and C1 reports reproduce Claude's complete phase 1 JSON including style and type. C1g keeps all seven additional R9 hits. It removes six C1 false positives, adds two Spanish hits and loses one English email-related positive vs C1 on authored probes. Four false positives above C0 remain (zero-based 15,16,20,21). A command like “Could you clear the table before dinner?” activates polite removal with a time adverb. C0 itself flags four benign inputs, including a Spanish explicit instruction against deletion. No policy here resolves intent safely. The guard deliberately inherits C0 positives.

Worst-case engine check preloaded each benign instruction itself as an active row. Physical ID loss was 4/22, 14/22 and 8/22 respectively. This is a stress test at maximal lexical overlap, not a population rate. The stricter local veto fails. Keep Claude's two sealed candidates unchanged. Future work should separate intent, object and authority to purge, preserving the original row on ambiguity.

## Preservation

Ten English two-fact examples in both orders. Success requires target removed AND independent fact present. With the intact row the planner loses both facts 12 times and leaves both eight times. The independent split scores 20/20 at the planner boundary. Eight hand-written veto controls stay intact. These include repeated words and anaphora, not comprehensive semantic dependency tests.

| Persistent engine | Both admitted | Exact outcomes | Missing before purge |
|---|---:|---:|---:|
| Intact | 20 | 0 | 0 |
| Split before admission | 12 | 12 | 8 |
| Split after admission | 20 | 20 | 0 |

Eight short siblings fail the standalone memory gate. Admission of the full message followed by splitting inside the isolated store hook resolves all 20, zero target survivors. The hook returns only the first ID to the caller. A real integration would need complete ID tracking, provenance, dependency and retrieval tests. Do not deploy this hook. These correlated examples cannot establish BEMULA gains.

## DEV ceiling and regression checks

The original MockJudge on 19 control streams recognizes 47/57 preservation probes in concatenated raw user text and 47 in active storage. F and Q retrieve 42 and retain all 42 after forgetting. Five stored hits are missing at retrieval, ten fail even on raw input. For retention the same counts are 85/120 raw and active, 77 retrieved. This diagnostic cannot distinguish wording mismatch from absent evidence. No extra post-forget read rule fixes the control ceiling. The 62 recovered controls (29 preservation and 33 retention), 29 surviving preservation items, the four strict Q/L successes and the three rounds of F/Q archive digests were verified unchanged. These are historical checks, not a replay of a changed system.

1,420 tests passed and 99 skipped in the master v3 suite plus Claude's C1 tests. Skips include unavailable optional dependencies, models and platform checks. No sealed G1/G2 result or G4 replay here. Do not substitute these diagnostics for Claude's pending confirmation.

## Reproduction

Use an isolated master ddf2dce export with these scripts and scripts/b100_r10_c1.py, scripts/b100_r10_phase1.py and tests/test_b100_r10_c1.py from 43beb6b. Use Python 3.11. With the consumed scratch directories holding one NNNN.json per dialogue (19 and 7 respectively), run three times in fresh processes.

```
python scripts/b100_r10_guard.py DEV19 R9_7
python scripts/b100_r10_engine.py
python scripts/b100_r10_order.py
```

For the independent phase 1 JSON comparison use Claude's phase1 CLI with and without --c1. For the archive check place b100_r10_ceiling.py in the unchanged #424 R9 DEV scratch directory alongside b100_r5.py, records, results and pinned sibling snapshots, and run it there. No raw cases or secret material are included.