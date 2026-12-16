# MAM-S0 | DEV report

[Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/49898001074)
· [Frozen protocol](https://github.com/webtilians/principiodelTodo/blob/9d47d021a5b393225392efb3ea83109db1015b99/docs/MAM_S0_PROTOCOL.md)
· [Completed replay](https://github.com/webtilians/principiodelTodo/actions/runs/49898341546)

Reject D. First runner stopped importing spaCy before inference (missing
Click). Pinning Click and Typer in the runner allowed the unchanged frozen
commit to run. The same 693 parents and reviews hashed to
`e8ca109b5e78355eec6b393ef0f9309df1ee7d392638ad02456211813789513c`.
Output digest `46d47fee24e71af32fbc9e6cac200eb5aa97f7b7596d2bee6d74d747238461fe`.

| Arm | Mixed separated / 13 | Mixed misses | Mixed damage | Other 0067 misses / damage | New control damage vs A |
|---|---:|---:|---:|---:|---:|
| A whole | 0 | 10 | 3 | 33 / 21 | 0 |
| B R2-F | 11 | 6 | 2 | 31 / 28 | 7 |
| C reviewed boundaries | 13 | 6 | 2 | 28 / 22 | 1 |
| D dependency subtrees | 1 | 8 | 6 | 31 / 55 | 35 |

0054 missed one interval without damage in every arm. 0069 had no
interval errors. Neither profile acquired new errors. No new control misses.
A and B reproduced the historical counts. C is privileged by construction.
It removes the structural conflict, yet NLI still makes eight mixed errors.
D leaves 12 blocked parents before selection. These are separate limitations.

Ledger checks passed for C and D across five rebuilds per layout, including
the check that only selected span IDs disappear. Synthetic provenance tests
hid a copy and a derived summary and preserved an associated sibling.
This measures explicit dependencies and logical visibility. No inference
about implicit paraphrases, physical purging, full production MAM or
independent model stability is warranted.

Next isolate extraction with a blinded semantic extractor scored on coverage
and neighbor preservation before selecting spans. Separately test a reader
on fixed C boundaries. Do not change both components in a single comparison.
