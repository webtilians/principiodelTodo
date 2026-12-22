# B100 R2-E.1 | Paired diagnostics, 16 December 2026

Use the existing R2-D plans from run 49822207859, slots 4, 7 and 8 together.
Pinned Bemula 862aff6be384835a7cedc8169fd88d3b5e8dc2c3, first request,
five paired repetitions per profile. No inference, storage mutation or Lite grading.
Run python -m scripts.bemula100_r2e review with paired.json under frozen/<slot>/.
A green workflow means valid replay, not acceptance of an arm.

## Frozen inputs

The script records canonical JSON SHA256 hashes of packets and trials.
Base 516c148 pins segmentation, both reader prompts and the input template.
gpt-5.6-luna, temperature 0, reasoning none, 40 sources per call in R2-D.
Prompt hashes computed by digest in the replay script:

- Planner 89d43c51b5c3d0e820ef94ad91594e6d33eca96c7d88e31bea5dfb628445d80b
- Verifier 1007ab1ca1dc5b3baad0315897097595f67f5170f0ae272a05f9ea4627b327f4
- Review rubric cd602c7c0d8e962156a5f3e69c575fecd37b136a2e7b119f6de6b7d82742ddad

No external judge in this phase. Before any scored model comparison pin and
hash the actual judge prompt including its formatting template, model version,
decoding, scoring code and matching control. Do not equate the verifier with that judge.

## Diagnostic rules

Keep source misses and extras separate. Print the intersection of linked turn
IDs touched initially and fully vetoed in every repetition. These turns require
review, not automatic deletion. For 0054 and 0069 require complete coverage
of the named target spans and zero overlap with the protected anchors in
every repetition. Anchors are post-hoc regression checks and cannot establish
semantic correctness. 0067 has no manual anchor verdict in this pass.
Do not pool repeated observations as independent samples.

## Before new inference

Give only the review packets to two independent readers, hide model decisions
and links, include unselected turns. Reconcile disagreements before scoring,
keep unresolved spans separate and report coverage. Lock the resulting label
file by hash. Then compare sizes 20 and 40, five paired runs with identical
input ordering and planner policy per profile, alternating execution order.
Require no additional labeled omissions or protected-span damage per profile
and paired trial, all anchors passing, and fewer total errors for advancement.
Report distinct plans and uncertainty separately. Confirm any improvement on
unused DEV cases before Lite. No model swap in this comparison.
