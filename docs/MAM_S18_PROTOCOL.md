# MAM-S1.8 | Semantic signals and deterministic transitions

Preregistered before implementation, 2026-12-17. Additive research stacked
on #375 at ba2d5415973a6f6c7a2054c88f693d25d28ae007. Synthetic only, no
production, DEV, Lite, or personal data. No integration on this result.

Can an explicit distinction between a change of topic, unresolved conflict
and authoritative replacement repair the three S1.7B failures while retaining
every earlier checked success?

1. Before inference, lock prompt, cases, scorer, tests, code and digests.
   Replay all five SHA-pinned S1.7B outputs, including earlier preflight.
   Require exact reproduction of 483/486 and only zero-based (raw,4,1),
   (new,0,1), (new,6,1) failures. No answer edits or scoring retries.
2. Live regression: unchanged 144 + 192 structured prompts, priors, per-ID
   checks and scorer. Re-extract the original 12 + 6 + 12 conversations and
   score all 60 + 30 + 60 decisions on the new reader's own reloaded states.
   Require 486/486, all three repaired, zero per-case regressions. Use all
   original inventories, independent spans and ledger checks.
3. Separately test 12 unseen histories of eight turns each (six EN, six ES).
   Each has three events, ambiguous opening, unrelated mention, positive
   assignment, topic switch mentioning a competing venue, unrelated
   interruption without an event, indirect replacement without an explicit
   correction command, competing unresolved evidence, and later authoritative
   clarification. Include both directions of venue/time reassignment.
   Require 96/96, 12/12 whole histories, report by turn and language.
4. Only observed messages enter extraction. Luna interprets the relationship
   to the tracked detail. Code validates a constrained semantic selection,
   controls pending/keep/suspend/replace, binds evidence and carries prior
   provenance across interruptions. Retain the S1.7B extraction, candidate
   generation and empty-evidence bypass rule. Never let a mere unrelated
   mention erase a pending or established state. Unresolved conflict suspends.
   New links require unique positive literal evidence on the current turn.
   Require exact inventories and independent spans, unchanged provenance on
   unrelated updates, zero invalid choices, unsupported links, missed
   withdrawals, collateral removals or drift across five ledger rebuilds.
   Validate provenance in addition to the existing state outcome checks.
   Malformed responses cannot count as valid abstentions.
5. gpt-5.6-luna, temperature 0, reasoning none, two workers per panel, no
   retries, 768 output cap for extraction and 256 otherwise. Upper bound
   624 calls: 336 structured, 42 extractions and 246 decisions. Log actual
   requests, bypasses, tokens and wall seconds per panel. Archive outputs,
   compare by case and turn, independently replay without inference.
   No inference on missing inputs. Transport failure = incomplete. Any
   failed veto rejects promotion. No averaging across panels. Preserve
   negative results. Passing permits independent confirmation only. No
   conclusion about physical deletion or BEMULA scores.
