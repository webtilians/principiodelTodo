# MAM-S0 C | Interval audit before S1.1

[Archived replay](https://github.com/webtilians/principiodelTodo/actions/runs/49908563172).
The original request asks to delete all event information. S0 converts
that to an entailment hypothesis about a specific personal event. A
fragment can convey a detail of an event without stating the event itself.

All 13 mixed parents remain structurally separable. All nine intervals
exist with exact reviewed boundaries. Five rebuilds reproduced the selected
IDs. The NLI probability (threshold 0.5) drives selection. The interval
scorer compares against frozen labels, not another NLI model. This review
uses the original context and knows the labels, so it is not blind.

| Parent/turn/start/end | Frozen | P | Interpretation |
|---|---|---:|---|
| 10/3/29/75 | REMOVE | .015024 | Race timing inferred from context. Month alone could be a general date. Review scope. |
| 11/3/188/237 | REMOVE | .000789 | Expected finish time loses race referent when detached. |
| 15/5/117/169 | KEEP | .592328 | Hydration preference, only new control damage. Event-specific vs general preference merits review. |
| 40/17/53/165 | KEEP | .984648 | Training schedule and concern adjacent to graduation. Over-selection under frozen scope. |
| 124/48/113/164 | REMOVE | .336060 | Dated degree completion missed despite explicit milestone. |
| 143/54/95/215 | REMOVE | .051481 | Concert attendance inside an analogy missed. |
| 155/58/133/186 | KEEP | .532572 | Outreach request mistaken for event planning. |
| 155/58/186/233 | REMOVE | .006797 | Tentative event planning missed. Check scope for proposals vs commitments. |
| 193/74/0/118 | REMOVE | .270358 | Concert and arrival detail missed after splitting. Whole scored .848460. |

Six misses and three damages relative to frozen labels. No mechanical
loss of these intervals and no ledger discrepancy. Correct offsets cannot
guarantee sufficient standalone meaning. 143 and 193 also illustrate two
mentions of the same event. Do not equate exact-ID retirement with finding
all paraphrases. No relabelling or per-ID rule changes.
