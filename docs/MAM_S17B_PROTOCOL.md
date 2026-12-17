# MAM-S1.7B | Live hybrid, frozen 2026-12-17

Stack on #374 at 67a35ac. Add files only. No DEV, Lite, user data or
production access. No model calls until historical preflight, unit tests,
input fingerprints and code lock are published. No tuning or retries.

Does live semantic selection with deterministic literal binding and an
empty-evidence gate preserve all 426 S1.7A retrospective checks on its
own evolving states and generalize to unseen raw sessions?

## Independent vetoes

1. Replay S1.5 archive checks, SHA-pinned S1.6 results and all 426 S1.7A
   hybrid checks. Require 336 structured, 60 session and 30 probe passes.
2. Run the same 144 + 192 structured prompts live with untouched S1.4
   (same archived priors), scorer and per-ID vetoes. Require 336 checked
   correct, zero invalid, missed or damaged checks.
3. Run all 12 + 6 archived conversations live from raw messages with new
   extraction calls and the candidate's own serialized prior states.
   Require all 90 checked decisions and 18 whole trajectories. Every
   earlier checked success is protected. A win never compensates a loss.
4. Separately generate 12 unseen five-turn synthetic histories, half
   English and half Spanish, three appointments per history. Balance
   explicit and ambiguous initial assignments within each language.
   Include simultaneous appointments, shared venue, negated clues,
   conflict, corrections, repeated references with different polarity,
   and unrelated follow-ups after resolution. Require all 60 decisions
   and 12 whole trajectories. Report by language and initial condition.

For both conversation gates require exact event inventory, independent
preference and detail spans, no invalid choices, unsupported links,
withdrawal misses, collateral damage or drift after five ledger rebuilds.
An initial message must allow a clear assignment. Preserve unrelated
existing links, suspend unresolved conflicts and replace corrected ones.
Code derives literal candidates and turn offsets from observed text.
Model selects a semantic action or candidate, never writes the citation.
Bypass model decisions only when no admissible evidence and no previous
link require interpretation. No labels or future turns in prompts.
Measure actual calls, bypasses, tokens and wall time per panel. Preserve
outputs and compare by case and turn. Require at least one decision saved
in the 90 regression states. No token saving claim from request counts.

Use gpt-5.6-luna temperature zero, reasoning none, two workers per panel,
256 output tokens for decisions and structured prompts, 768 for extraction.
Maximum 516 calls (336 + 30 extractions + 150 decisions). Transport failure
is incomplete. Keep failed runs. No retries for score. Any veto rejects
promotion. A pass merits independent replication only. No direct comparison
of newly worded inputs to historical accuracy or inference about erasure.
