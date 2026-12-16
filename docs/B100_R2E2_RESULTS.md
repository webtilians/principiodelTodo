# B100 R2-E.2 | Blind review and historical replay

[Successful replay](https://github.com/webtilians/principiodelTodo/actions/runs/49833531975)
at 7979ecb. Two separate AI reviewer sessions, same model family, no debate,
link labels, plans or peer answers supplied. These are provisional labels,
not independent human ground truth. Review files are in research/b100/r2e2.
Lock e39914de606771a9a54eaa16d6db5d9d8d6ffc6ed96fa3a3c2ccfaee0793f83e.
The first run stopped before scoring because apostrophes in 33 reasons
changed during transport. Restoring the original characters reproduced
the local hash without changing decisions or boundaries.

## Coverage

649/693 original spans agree throughout (93.65%). All 44 disagreements
are in 0067 (175/219 fully agreed). Reviewer A produced 725 rows, B 715.
After boundary alignment 0067 contains 70 REMOVE, 139 KEEP and 49 UNCERTAIN
intervals. Disagreements remain unscored. 0054 has 1 REMOVE and 263 KEEP.
0069 has 1 REMOVE and 209 KEEP.

## Five archived repetitions per profile

Each cell gives missed REMOVE intervals / damaged KEEP intervals, summed
over five correlated plans. These are planned edits, not storage writes.
Do not compare counts directly with the earlier source-level metric.

| DEV | Initial | Verifier | Intersection |
|---|---:|---:|---:|
| 0054 | 0 / 39 | 0 / 67 | 0 / 37 |
| 0067 | 135 / 287 | 189 / 114 | 217 / 61 |
| 0069 | 0 / 0 | 0 / 0 | 0 / 0 |

In 0054 the original anchors passed but other content would be lost in
three of five initial plans. In 0067 the intersection avoids 226 damaged
intervals at the cost of 82 additional misses. It fails the no-regression rule.
A source hit can be misleading. In turn 50 a persistent veto protects
a spreadsheet setup clause, whereas the linked event is a laptop purchase.
In turn 45 a persistent veto blocks removal of the job start itself.

## Structural limit

13 original spans in 0067 contain both agreed KEEP and REMOVE intervals
(10 pure mixed, 3 also containing uncertainty). Any all-or-nothing selector
on the current boundaries incurs at least 13 interval errors per plan,
even with perfect classification elsewhere. This bound depends on the
locked rubric and existing segmentation. Do not feed review labels to inference.

Preserve the preregistered 20/40 control comparison. Test finer evidence
boundaries separately with batch size and model held fixed, then confirm
on unseen DEV profiles. No live comparison or Lite evaluation performed.
