# DEV: a proposal's date is not its confirmation time

Base for local test: draft PR #274 at c1cdad37cf94b440d639960a644c8d1dd1ee7573;
no change to that branch, no paid inference, real workspace or CONFIRM set.

Synthetic Acme reception on 2026-07-14 (times in UTC). A: lateral entrance
effective at 08:00, confirmed through the portal by the owner at 07:30.
B: use main entrance; proposed by a different member through OAuth with
optional client-controlled date, then selected for confirmation by the owner.
Read after both events with a separate authorized OAuth client and ask two
historical questions: which final confirmed instruction applied at 10:00,
and which applicable instruction had already been confirmed by 10:00.
Effective time comes from the exact selected Spanish words, not app metadata.
Server-controlled fixture clock sets the time of the real confirmation handler.

Frozen B cases (app-supplied timestamp | effective in quote | human confirmation
| applied, confirmed as of cutoff): 08:30 | 09:00 | 13:15 | B,A;
08:30 | 14:00 | 09:15 | A,A; 08:30 | 09:00 | never | A,A;
08:30 | 09:00 | 09:15 | B,B; 07:01 | 09:00 | 13:15 | B,A.
Replay the initial proposal in the first case after confirmation; test same
record, confirmer, date and text. Unconfirmed proposals never count as decisions.

Compare same two returned records, original text and order at limit 2 and
one company_recall call per evaluation: order-last decision, effective-time
only (assumes any final decision was already confirmed), confirmation receipt
as both clocks, and separate effective + confirmation clocks. Count false
assertions, missed resolutions and returned characters. No retrieval superiority
claim: there are only two candidates. Do not treat clock receipt as wall-clock
commit proof or extrapolate from the fixed explicit-time language.

Pass = 10/10 dual with zero false assertions, original proponent and portal
actor distinct, no alternate byte revision or approval from app metadata.
Next if passed: fixed retrieval budget with distractors; if text lacks a time,
abstain at that precision rather than filling it from metadata. If actual
company_recall omits or changes authority, report that first.
