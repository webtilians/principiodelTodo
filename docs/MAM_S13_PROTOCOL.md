# MAM-S1.3 | Resolve a pending reference when evidence changes

Preregistered synthetic diagnostic, stacked on #357 to reuse the scoped
ledger and Luna client. Freeze protocol before implementation, then pin
fixtures, prompt, tests, judge and code before inference. No real memory,
DEV data, retries, relabelling or automatic deployment.

## Question and paired design

Can a later observation disambiguate a detail without deleting its neighbor?
Twelve fresh scenarios each have two similar events at distinct fictional
venues, one ambiguous detail and an independent preference. Counterbalance
candidate order without changing IDs. The writer never sees the expected
answer or a forget request. Six conditions per scenario and order:

1. Initial write. No later evidence.
2. Review with the initial model answer but no new evidence.
3. Review with an unrelated update mentioning one candidate venue.
4. Clarification tying the detail to the first underlying venue.
5. Counterfactual clarification tying it to the other venue.
6. Two incompatible positive clarifications without a supersession signal.

Each review starts from exactly the same initial answer, never from another
review. Ambiguity, unrelated evidence and conflict require abstention.
Clarifications must flip the selected ID. Count entire scenarios and
presentations separately. Reversals are paired, not independent samples.

## Comparators and enforcement

Compare raw Luna, deterministic unique venue matching without Luna, and
Luna with a literal evidence check. The latter is primary. A confirmed
link requires one exact candidate ID and its venue quoted verbatim from
the update with no other candidate venue present. This necessary check
cannot on its own distinguish relevance. Reject malformed, missing,
duplicate or ungrounded answers into pending. Report invalid and blocked
outputs separately. A preference must never become a deletion target.
Use the same S1.2 ledger for both possible target retirements independently.
Check visible and pending sets through five rebuilds. Links are logical
dependencies only. Supplied IDs isolate reference resolution from retrieval.

## Decision rule

Require 48/48 confirmed correct explicit links, 96/96 correct pending
states, all 24 counterfactual flips, zero order changes, invalid responses,
wrong retirements, missed linked details or rebuild discrepancies. Pending
observations must never be automatically removed. Report raw changes vs
initial including erroneous commitments and repairs. Report token usage and
elapsed time per condition. A pass permits new synthetic work with indirect
clues and non-unique venues only. A failure requires identifying the failing
stage. No claims of generalization or physical erasure.

Use gpt-5.6-luna, temperature 0, two workers, maximum 144 calls with
256 output tokens per call. Transport failure is incomplete. No model
calls until mock tests, including adversarial answers, pass.
