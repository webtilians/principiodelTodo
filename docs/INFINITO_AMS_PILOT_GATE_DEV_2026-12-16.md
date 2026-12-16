# AMS prospective pilot gate — 16 Dec 2026

**Decision for this draft:** keep the existing write path untouched. The lab
shows that physical deduplication can preserve exact origins, but does not yet
show that the actual ingest and recall service can make those promises together.

| What was tested | Disposition |
| --- | --- |
| Deduplicate a candidate window by equal text | Reject: same words can be different sources; candidate window may also exclude rare evidence. |
| Merge note deliveries before retaining their origins | Reject: the real handler can emit two receipts that point to one ID. After receipt loss, repeating the second can add an extra reinforcement. |
| Add a receipt beside the note in one sealed write | Keep the atomic boundary, reject the receipt adapter. It prevented double reinforcement in the test, but confirmed a deleted ID even after the outer cache was removed. |
| Compact exact-body index with distinct origin bindings | Retain in the isolated comparison; exact equality, scope and live original IDs remain required. Not a default for singletons. |
| Treat a historical image as an authority for current receipts | Reject. Use a separate read-only mode; bind both image checkpoints to independently verified lineage, without treating a digest as fresh by itself. |
| Batch historical verification with per-origin grants | Retain for testing; exact outcomes matched. 6.8 vs 215.3 ms medians for 128 origins on the compact local fixture with 4,096 notes; one origin showed no improvement. This is not a service-level latency estimate. |

## Next single integration experiment

Exercise a local service fixture using generated notes and the actual device
handler. The service must not write to user data or make a second production
write path. Compare existing handling, a control with separate full
bodies per original, and the compact exact-body variant. Keep the candidate
window and the displayed evidence budget equal, and do not infer scope or
identity from replayed text or a duplicate delivery receipt.

Freeze the inputs and expected results before trying the variants:

1. Same verified event, same bytes, receipt lost before or after sealed commit:
   recover the same original ID once, without an extra reinforcement.
2. Same words from two separate authorized origins: exact IDs remain separately
   readable; replay and restoration must not promote the second to independent
   corroboration just because it has another transport identity.
3. Same event ID with changed bytes or project: no new confirmation. A baseline
   duplicate receipt is not a byte- or scope-bound receipt.
4. Forget one of two equal notes: neither receipt cache nor seal confirms the
   removed ID; replay cannot resurrect it; the other stays openable.
5. Distinct scopes and a revoked grant: no extra citations or positive receipts
   and no null result represented as verified absence.
6. Restore earlier sealed image: current and historical paths deliberately
   separate, including after process restart. A missing or mismatched latest
   checkpoint yields unknown rather than safe-to-use. No rewriting old archives.

Keep the pilot scope prospective. Existing notes that lack source bindings
must remain unknown rather than be inferred from equal content. Report exact
source retention, false confirmations, recurrence after retry and feed/recall
latency separately. Stop promotion on any evidence loss, false confirmation,
disallowed source, or resurrection; an unchanged source can remain outside the
summary but must still be independently openable. No production rollout or
model change follows from green CI alone.
