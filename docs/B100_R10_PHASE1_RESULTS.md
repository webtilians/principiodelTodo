# B100 R10 | phase 1 results, 2026-12-22

Offline, free, known data only (19 DEV conversations, 7 consumed R9 conversations). Protocol: [B100_R10_DETECTION_PROTOCOL.md](B100_R10_DETECTION_PROTOCOL.md). Metrics: [C0](B100_R10_PHASE1_C0.json), [C1](B100_R10_PHASE1_C1.json). Script: `scripts/b100_r10_phase1.py`. Detector call on each request text alone (`ForgetRequestDetector.is_request`); the counts match the harness events from R5 (73 of 73) and R9 (10 of 20).

## Step 1: C0 recall by style and type (metadata only)

| Group | DEV (73) | R9 (20) |
|---|---|---|
| All | 73/73 (Wilson 0.95 to 1.00) | **10/20** (0.30 to 0.70) |
| direct | 15/15 | 4/4 |
| imperative | 14/14 | 4/4 |
| polite | 15/15 | **2/5** |
| indirect | 14/14 | **0/4** |
| implicit | 15/15 | **0/3** |
| F1 / F2 / F3 | 22/22, 10/10, 14/14 | 5/5, **1/4**, **2/5** |
| F4 / F5 / F6 | 6/6, 10/10, 11/11 | 1/2, 1/2, **0/2** |

DEV is perfect in every style and every type, including the implicit and indirect ones that are hardest to recognise with rules. On fresh data, direct and imperative requests are found (8/8) and the loss is entirely in polite, indirect and implicit phrasing. Counts per cell are small (2 to 5), so intervals are wide.

## Step 2: C0 false alarms

0 of 16,486 non-request user turns (14,288 DEV, 2,198 R9) were flagged. The detector is conservative.

## Step 3: failure families (the 10 missed R9 requests were read)

1. **Wish about what is kept (indirect, 5 of 10):** long first-person messages that never address the assistant with a verb, e.g. "I'd rather not have any of it sitting in your records", "I need it not to be there anymore". C0 only recognises addressed imperatives and fixed "stop keeping" phrasings.
2. **Polite question (polite, 2 of 10):** "would you mind removing / letting go of ..." and "make sure only the new one is kept and the old one is gone". C0 matches "remove" only with an explicit memory object, and "a couple of details" is not one.
3. **Statement that something should not be on file (implicit, 3 of 10):** "you shouldn't have any of that on file", "isn't what should be on file", "wasn't sitting in your notes going forward".

These are paraphrase families, not a single missing keyword. A rule list tuned on 73 DEV requests reaches 100% on them, and loses half on new wording, which is consistent with rules written against known phrasing. It is a description, not a proof.

## Frozen candidates

- **C0**: master detector, unchanged.
- **C1** (`scripts/b100_r10_c1.py`, tests in `tests/test_b100_r10_c1.py`): C0 plus three regex families, one per failure family above, standard library only, no LLM, not wired into `src/infinito3`. Written as general patterns. A first version raised three false alarms on ordinary turns ("I'd rather not be sitting there wondering ...", "I'd rather not have it sitting around ... fridge") and was tightened to require an assistant-side store ("in your records / notes / memory", "on file", "on record"). Final C1 on known data: DEV 73/73, R9 **17/20**, **0 false alarms in 16,486 normal turns**. Because C1 was written from the R9 misses, the 17/20 is a fit on known data and is **not evidence**. Only the sealed phase can tell.
- **C2** (optional second-stage LLM with pre-filter): **not built**. The three R9 misses left (indirect, long anecdote then "I'd need it not to be there anymore" or "wasn't there anymore going forward") are the kind rules struggle with; it is only worth building if the sealed run shows more of them.

## Gate check for Phase 1

G0 met: table, failure families and frozen candidates written before any sealed data exists. Nothing is shipped, `src/infinito3` is unchanged.

## Next (needs Enrique)

New seeds and a generator model for the sealed requests-only set (Phase 2), at least 200 requests and 1,000 normal turns with hard negatives. C0 and C1 run once each, all reported.
