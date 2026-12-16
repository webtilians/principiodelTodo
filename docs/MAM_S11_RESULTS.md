# MAM-S1.1 | Synthetic gate rejected

[Historical audit](MAM_S11_AUDIT.md) · [Frozen protocol](https://github.com/webtilians/principiodelTodo/blob/6c5c9cc98708cc0bb74509448b00f571989b2fb3/docs/MAM_S11_PROTOCOL.md)
· [47 tests](https://github.com/webtilians/principiodelTodo/actions/runs/49909003296)
· [Validation](https://github.com/webtilians/principiodelTodo/actions/runs/49909097409)

Preflight initially lacked pytest for two adjacent test modules. The corrected
runner passed against unchanged commit 6c5c9cc. No new DEV inference or
production operations. Historical S0 replay was separate from this gate.

Input digest 3acc604dcc26d64b11dde659f78a674cd419f8e18a5099d3af2284a28e9b8d95.
Output digest e63fab8e3c280f639a5d94743021a6016eab6e37ebe458cdc13db35860980d44.

| Contract | Correct | Failures | Entire items correct |
|---|---:|---|---:|
| Letter and exact text | 92/168 | 75 wrong, 1 invalid | 0/12 across 14 presentations |
| Independent boolean | 19/24 | 5 missed targets, 0 damaged neighbors | 7/12 |
| Context-dependent boolean | 10/24 | 10 missed targets, 4 damaged neighbors | 1/12 presentations |
| Literal extraction | 24/24 | 0 | 12 split and 12 intact |

The ledger reproduced selected IDs after five rebuilds. These are synthetic
ID checks, not tests of implicit references or physical erasure. The tasks
differ in unit of scoring, number of presentations and available evidence.
Do not interpret percentages as a controlled estimate of format effects.

## Diagnostic counts

[Archived inspection](https://github.com/webtilians/principiodelTodo/actions/runs/49909579247)
used the same parser and unchanged answers. In JSON, 29 of 42 neither
cases produced both. In independent binary selection 7/12 requested
targets were selected, with 0/12 independent facts selected. With
context-dependent details, only 2/12 requested details were selected
and 4/12 independent neighbors were selected. Six scenarios each appeared
in two orders. The four false selections span three scenarios.

The synthetic extraction arm and selection arm use different examples.
No end-to-end conclusion follows. The direct prompt used "retired", an
ambiguous term. Before more models or DEV, isolate wording and referent
resolution on new matched synthetic examples. Pair explicit event names
with indirect references, keep the same target and distractor semantics,
and test direct disclosure questions separately from removal decisions.
