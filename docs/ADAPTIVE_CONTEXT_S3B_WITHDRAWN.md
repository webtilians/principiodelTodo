# S3-B — withdrawn before measurement

[Protocol](ADAPTIVE_CONTEXT_S3B_PROTOCOL.md) frozen d359bc9, code locked
f2ea5bc. Withdrawn 2026-12-17. No attempt was run, scored or inspected.
Replaced by S3-C, preregistered separately.

**Reason: the test passes by construction.** S3-B reused the S2 generator
(`s1_histories.generate` plus `s2_histories` noise). On the consumed S2 data:

- All 30 non-ambiguous tasks have an active, visible `work` note whose
  `sources` equal exactly `label["required"]`.
- All 36,720 noise rows have layer `topic`. Noise never occupies the `work`
  or `current` layers.
- `s3b_links.linked` follows the most recent validated work note of the
  matched topic. On this generator that note is unique and points at the
  answer, so traversal reads the answer key. The gain would measure the
  generator, not retrieval.

The same structure explains part of S2: resume tasks were protected through
the work pointer and ambiguous tasks through the `current` layer, 12 of 36.
On the other 24 tasks C and D were identical at every size and R beat D at
1,024 (5 vs 3 of 24).

## Disposition

- The S3-B inputs (36 histories, labels, seeds) were generated but never run.
  Their seeds are burned: never reuse them, as development or confirmation.
  `seeds.json` SHA-256 45cfad60342cbaa330fcff40ec12cf02bc4b286f41c58c8b562e542ace8e214c,
  `histories.json` a478813565f019522497cd4c1b2d16d56028f671ecca4996d1f80d7feba724d5,
  `labels.json` 452c39703a16f1962b79d967b391539ba2568290a575311c86ebfd4784dafb61.
- `observatory/s3b_links.py` stays unchanged and is reused as an arm in S3-C,
  on a workload where links are imperfect and noise occupies every layer.
- `s3b_trial.py` and `s3b_test.py` stay in the tree for the record. No result
  from them exists or will be produced.
- The S2 raw data was read for this diagnosis only. It stays consumed.
