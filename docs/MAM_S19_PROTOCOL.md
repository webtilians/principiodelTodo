# MAM-S1.9 | Source clauses and paired extraction

Frozen 2026-12-17 before implementation, based on the S1.8 archive and
additive research files at 905a69c (#378, absent from master).
No previous reader edits, production writes, DEV or Lite cases.

Question: can deterministic boundaries and assertion-scope checks repair
the 14 S1.8 losses without sacrificing the successful transitions?
A unique weekday is insufficient evidence if the supporting clause is
hypothetical, cancelled or negated. Keep original character positions.
Require an exact, unambiguous original fragment before binding a span.
No substitution from a gold answer, prior turn or guessed text.

## Frozen panels and vetoes

- Verify S1.8 and ancestral artifact hashes and replay the recorded
  decisions before inference. Match 568/582, the same 14 failed keys,
  including the three repaired S1.7B cases. Freeze code, prompts, tests,
  case fingerprints and manifest before live execution.
- Repeat the unchanged 336 structured checks live. Require 336 correct
  by ID with no invalidity, missed withdrawal or damage.
- For each of the 42 existing conversations (246 states), run two arms.
  Fixed starts from actual S1.8 extraction outputs including the two
  short spans, never from corrected labels. Live uses freshly generated
  extractions with the unchanged S1.8 prompt. Apply identical S1.9
  grounding and S1.8 transition semantics to both. Each arm reloads its
  own serialized history. Couple identical decision prompts within a
  case and step by sharing the live answer. Never share across histories.
  Report extraction drift before/after grounding, paired outcomes,
  calls and bypasses. Require 246/246 in each, with zero previously
  successful states lost and all 14 misses repaired. No pooling.
- Separately run 12 fresh bilingual histories (six per language, seven
  turns each). Exercise a shared weekday, hypothetical or unbooked
  appointment, negation following a clue, independent adjacent preference,
  positive assignment, cancellation of an unrelated option, interruption,
  disputed evidence and indirect replacement. Require 84/84, 12/12 whole
  histories, report by turn and language. Include focused unit checks
  for mixed clauses, ambiguous substrings and competing candidate IDs.
- Every raw panel requires exact event inventory, original detail and
  preference, valid action and provenance, unchanged evidence across
  interruptions, zero unsupported links, missed withdrawals, collateral
  damage or drift across five simulated ledger rebuilds. Invalidate the
  full trajectory for an inventory/span mismatch, as in S1.8.
- Live gpt-5.6-luna temperature zero, reasoning none, two workers per job.
  768 output cap for extraction, 256 otherwise. Maximum 966 calls
  (336 structured, 54 extractions, up to 492 paired decisions and 84 new).
  No retries, post-hoc rescoring or tuning. Record actual calls, tokens,
  elapsed seconds, outputs and case deltas. Replay without inference.
  Transport failure is incomplete. Any veto rejects promotion. A pass
  warrants independent validation only. No claims of physical deletion,
  generalization beyond synthetic English/Spanish or benchmark improvement.
