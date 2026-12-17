# MAM-S1.10 | Independent wording stress test

Frozen before writing fixtures or running inference. Parent #379 at 1ffd15b.
Evaluate the unmodified S1.9 reader, prompts and transitions. Synthetic data only.
No production writes. No Lite data. No tuning or rescoring on this set.

1. Reconstruct the archived S1.9 outputs from pinned hashes and requests,
   including the paired 246 controls. Require 666/666 and the prior replay gates.
   Pin code, messages and gold trajectories before live calls.
2. Repeat the 666 original live checks by panel and key with fresh extraction.
   Score only the live arm. Any lost success vetoes promotion.
3. Add twelve separately written nine-message dialogues, six Spanish and six
   English. No substitution generator. Vary topic, phrasing, evidence order and
   placement of interruptions. Each includes three bookings with overlapping
   attributes, a separate habit, an unpunctuated ambiguous clue, positive
   assignment, two successive unresolved contradictions, authoritative
   resolution, actual cancellation of the linked booking, a distraction and
   a confirmed replacement. Cancellation must invalidate the current link.
   This measures link state, not persistent deletion or event lifecycle.
4. Freeze per-turn expected event or pending and phase. Require 108/108,
   12/12 whole dialogues and unchanged source on interruptions. Exact original
   inventory, detail and independent note required throughout. Use S1.9
   provenance and five simulated rebuild checks. No damage, missed withdrawal,
   invalid action or unsupported link. Report failures by key, phase and language.
5. One live pass with gpt-5.6-luna, temperature 0, reasoning none, two workers
   per panel, 768 extraction and 256 decision output tokens. At most 840 calls
   (336 structured, 66 extractions, 438 decisions). No retries. Transport loss
   means incomplete. Archive outputs, costs in tokens, timings and request hashes.
   Reproduce offline before reporting. Any failed gate blocks promotion.
   Even a pass requires external validation. Independent wording here means
   new hand-authored inputs, not an external author or a blind benchmark.
