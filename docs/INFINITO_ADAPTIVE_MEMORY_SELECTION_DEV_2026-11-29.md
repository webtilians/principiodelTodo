# AMS-DEV: adaptive memory selection

Status: synthetic development harness, not a production gate. Task INFINITO 88d03d7b; proposal d858f7fb-01cb-471a-bbbd-e8a5afc946ed.

## Question and controls

Can observed later use improve memory admission without sacrificing evidence needed for future tasks? RuleBasedMemoryGate stores most safe statements; it is intentionally permissive after E10. The MCP path with explicit metadata (_remember_for_work) bypasses much of that gate, and the decision to call remember is made by the upstream agent. This experiment only studies admission of gate-eligible statements, not upstream extraction or production MCP behavior.

All inputs and tasks are generated, with new IDs and no real account data. Six observable categories, 60 episodes x 12 candidates, three fixed DEV seeds (2901–2903), later evidence demand within three episodes, and a midstream distribution shift. Category labels are oracle-supplied fixture metadata, not a tested classifier. No use of LLMs, secrets, production memory, or irreversible deletion.

Arms:
1. Actual permissive text gate.
2. Adaptive shadow: beta-binomial estimate per category, prior (1,1), retain under eight observations or at estimated utility >=0.30. Decisions, corrections and explicit saves protected within eligible input. Shadow feedback sees all candidates after their full horizon.
3. Adaptive retained-only: same policy, feedback only for simulated retained memories, exposing selection bias.
4. Random count-matched: same retained count per episode as shadow, same protected items; retrospective control, not a deployment policy.

A candidate's text, category and explicit-save flag are known at admission. Future task demand enters feedback only at episode t+4. The complete synthetic corpus is held in memory solely for offline evaluation. A label means observed evidence demand within the defined horizon; a negative label does not mean permanently useless. Shadow feedback is deliberately optimistic compared with real deployments.

## Measures and decision

Report counts/UTF-8 bytes (storage proxy, not measured monetary or inference cost), required evidence retained/missing, additional missing relative to baseline, retained items with no observed demand, complete multi-evidence task availability (not actual task success), protected loss, and category breakdown. Trace time and support. No aggregate score may hide evidence loss. Fixed random comparator count controls for volume reduction.

Run from an environment where infinito3 is installed:
```sh
python -m observatory.adaptive_memory_selection > ams-dev.json
python -m pytest tests/test_adaptive_memory_selection_v3.py -q
```

DEV results are diagnostic only. For a separately frozen CONFIRM protocol, use unseen independent scenarios/data with evaluator-controlled labels, varying delays, rare critical facts, contradictory updates, real classifier errors, and meaningful task outcomes; do not tune on CONFIRM. Proposed release research gate (not a claim of achievement): zero additional missing critical evidence, at least 99% retention of baseline-required evidence, no reduction in complete critical tasks, >=20% fewer stored bytes, improvement over count-matched random on evidence and task completeness; report uncertainty across independent scenarios. Freeze exact definitions and gates before new data. A failed gate is a valid scientific result and must not be overridden by reducing storage.

Future shadow instrumentation must be opt-in, preserve original data, observe actual retrieval/task feedback rather than treating retrieval frequency as usefulness, handle late outcomes, exposure bias, source provenance, consent, access controls and forget propagation. SensitiveInformationFilter and ForgetDetector remain mandatory before any gate. No production policy or automatic deletion is authorized here; local/remote providers and M1/M2/M3 protocols unchanged.
