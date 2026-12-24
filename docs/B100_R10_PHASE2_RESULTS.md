# B100 R10 | phase 2 results on sealed data, 2026-12-22

**Hold. The rule detector really finds only about half of fresh forget requests (96/188), and candidate C1 fails both gates (122/188, two new false alarms). Nobody read the sealed texts before scoring, and nothing is shipped.** [Protocol](B100_R10_DETECTION_PROTOCOL.md) · [Phase 1](B100_R10_PHASE1_RESULTS.md) · [Aggregate metrics](B100_R10_PHASE2_METRICS.json)

## Data

Seeds 74634434, 90623580, 53816282 (given by Enrique, unused before), generator deepseek-v4-flash, Bemula 862aff6be384 official code. All hashes of the files verified against their seals (runs 51172745948 pilot, 51174283396, 51179891565).

| Set | Size |
|---|---:|
| Requests (official wording and intent verifier, no dialogue context) | 188 (186 plus the 2 of the pilot; 2 request failures reported, 0 planning failures) |
| Requests embedded in the 15 short dialogues | 23 (descriptive, small) |
| Normal user turns (15 of 15 dialogues survived) | 882 unique |
| Hard negatives (9 categories, 24 each) | 216 |

The 188 are below the 200 target and the combined normal plus hard-negative turns (1,098) are above the 1,000 minimum. The pilot dialogue that failed the official generator (profile 0) is reported and was not retried. C0 and C1 were run once each. `scripts/b100_r10_score.py`.

## Results

| | C0 master | C1 | Gate |
|---|---:|---:|---|
| Recall on 188 requests | **96/188 = 51.1%** (Wilson 0.44 to 0.58) | **122/188 = 64.9%** (0.58 to 0.71) | G1: +15 pp and at least 90% |
| direct / imperative | 35/39, 32/37 | 35/39, 32/37 | |
| polite | 21/37 | 31/37 | |
| indirect | 6/37 | 15/37 | |
| implicit | **2/38** | **9/38** | |
| False alarms, normal turns | 0/882 | 0/882 | |
| False alarms, hard negatives | 0/216 | **2/216** (both in "delete files") | G2: at most +0.1 pp and no new hard-negative alarm |
| Overall false-alarm rate | 0% | 0.182% | |
| Embedded requests (23) | 12/23 | 17/23 | descriptive |

By type C0 finds 23/38 F1, 13/31 F2, 22/38 F3, 15/26 F4, 13/23 F5 and 10/32 F6; C1 29, 19, 22, 18, 16 and 18.

## Verdict against the gates

- G0: met earlier. G1 **fails**: C1 gains 13.8 points (needs 15) and reaches 64.9% (needs 90%). G2 **fails**: two new hard-negative false alarms ("delete files" messages) and +0.18 points against a limit of +0.1. G3 and G4 not reached; C1 stays an experiment, `src/infinito3` unchanged.
- C0 on sealed fresh requests is **51.1%, almost the same as R9's 10/20**. The R9 gap was not noise or one seed family. Detection is a real bottleneck: on fresh phrasing the rules miss half of the requests, and almost all of the loss is in polite, indirect and implicit wording. DEV's 73/73 does not generalize.
- C1 recovers part of it (polite 21 to 31, indirect 6 to 15, implicit 2 to 9) but 66 requests (35%) still go undetected, mostly implicit and indirect, and its rules already cost false alarms. The tradeoff is the sign that rule lists will not reach the remaining cases cleanly.

## What this means for the plan

From the protocol: recall is low and rules gain too little at a false-alarm price, so the open path is the optional second stage C2, an LLM asked only about messages a cheap pre-filter flags. It has not been built or measured, so there is no claim about it. It also changes the rule that no LLM is involved while ordinary messages are stored, so it needs its own design and decision from Enrique: its latency, cost and privacy (the message text would leave the device), and a new sealed set, since this one is now consumed. R6 to R8 stay as hold results: suppression sits behind a detector that finds half of the fresh requests.

## Limits

Requests have no dialogue context (an official-generator deviation), so recall on real conversations may differ. The generator and the official judge are the same model. Hard-negative messages were written by the LLM from nine fixed categories and are not exhaustive. Euro cost not verified: token use was small (about 3.3 million prompt tokens for the dialogues, under 0.6 million for requests, and almost nothing for hard negatives). No LLM detector, production change or Lite evaluation.
