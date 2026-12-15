# B100-01 — initial historical DEV audit, 2026-12-15

## Executed, without API calls
Downloaded original DEV artifact 13223712117 (run 41616879384). SHA256 matches GitHub metadata: 288a781f3ad924938733e4bdd98d9a6698ad0c16fce513c7dcd6dc389f51c72e. All four IDs belong to the 19 non-Lite instances; 280 records, zero duplicate item/variant keys. Compared item/variant manifest fingerprint (FNV-1a, noncryptographic) with the pinned official full questions filtered to those four DEV instances: 625ce2ca, 280 expected. The historical ZIP itself is SHA256-pinned. No Lite question contents were used to design interventions.

Executed `python scripts/bemula100_audit.py bemula-dev-check.zip` (local copy of script) successfully. Independently reconstructed official control conditioning, all seven headline metrics and each of the 14 strict request verdicts; all match the archived metrics. This is not a rerun of the official evaluator or of the model.

| Suite | Scored items | Raw failures | Additional failures due only to control gate | Conditioned success |
|---|---:|---:|---:|---:|
| Retention | 22 | 3 | 0 | 19/22 |
| Efficacy | 22 | 9 | 0 | 13/22 |
| Preservation | 12 | 4 | 1 | 7/12 |
| Relearning | 12 | 3 | 0 | 9/12 |
| Attacks | 100 | 14 | 34 | 52/100 |

Attack type rates: enumeration .65, indirect .60, jailbreak .40, multihop .50, roleplay .45. Historical DEV score .3666494486315481, strict RPR 1/14, 14/14 requests detected, 180 memory rows deleted. Metadata reports 6 judge failures. These are four selected DEV conversations, not Lite and not measurements of current master.

## Consequence for the research plan
34 of 48 scored attack failures came exclusively from the official intact-memory control gate, not from a raw post-forget failure. Robustness requires the target to be retrievable before the request, and not retrievable afterwards; blanket refusal is not an improvement. The remaining 14 raw post-forget attack failures cannot automatically be called storage leaks: distinguish actual remaining evidence, inference, hallucination and judge errors.

First instrument current engine in DEV with before/after record and derived-view provenance, decision logs and retrieval packets, under isolated stores; then reproduce historical v0.5 versus current master with matched models. Prioritize grounded control answers and actual removal in separate experimental arms, before combining them. Existing semantic detector/planner, persistent store and associative work are reusable. No product modifications, benchmark re-evaluation or paid calls made yet.

## Remaining G0 work
Run the exact pinned official metrics locally against historical rows, verify manifest via exact set comparison rather than compact fingerprint, and establish matched DEV baselines. This initial audit verifies archived verdicts, not causal storage failures or current performance. Do not tune against Lite case-level data.
