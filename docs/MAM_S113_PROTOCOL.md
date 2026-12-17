# MAM-S1.13 | Generalization and repeatability

Frozen before new fixtures or implementation. Base #382, b163158.
Evaluate S1.12 unchanged. No tuning, added hints, production writes or Lite data.

## Design

- Verify hashes and replay all 982 previous keys and earlier gates before
  inference. Lock executable, manifest, text, turn labels and prompts by
  commit and digest. Repeat those 982 live in each of three passes.
- Add twelve synthetic individually written histories (six Spanish and six
  English). In each language, four single-detail histories of 6, 7, 8 and
  9 turns cover pronouns without names, informal fragments, ambiguous
  mentions, overlapping compound names and changes in evidence order.
  Two further histories per language have two concurrent disputed details.
  The reader supports a single tracked detail per initial message. Start
  two independent nine-turn tracks per such history with separate opening
  notes and identical subsequent messages. No routing of later messages.
  This tests isolation given separate seeds, not automatic decomposition.
  60 single and 72 dual states per pass. Score by language, track type,
  primary turn phenomenon and complete history (both tracks must pass).
- Require exact S1.12 extraction, source, valid action and simulated
  withdrawal checks. Require unchanged proof for labelled asides. A missing
  literal option cannot excuse a missed pronoun. Report bypasses separately.
  Require 982/982 retained and 132/132 new, 12/12 whole, no damage,
  invalid action, unsupported association or missed withdrawal on every pass.
- Three fresh passes, no shared model answers or state across passes.
  Same messages, prompts, model and order per panel. gpt-5.6-luna temperature
  zero, reasoning none, two workers per job. Output caps 768 extraction and
  256 decision. Maximum 1222 calls per pass (336 structured, 108 extractions
  and 778 decision states). No retries, majority voting, reroll or rescoring.
  A transport failure is incomplete. Do not stop on a scored miss.
- Compare aligned keys across all three passes. Separate raw response text
  variation (including bypass status) from effective decision variation
  (event ID, pending, invalid or unavailable), always correct, always
  incorrect and mixed correctness. Compare raw extraction separately.
  Require zero effective variation and zero failed gates for promotion.
  Stability alone cannot establish correctness or statistical independence.
  Archive responses, request digests, tokens, timings and outcomes. Replay
  offline before final reporting. A pass supports further validation only.
