# MAM-S1 | Synthetic validation rejected before DEV

[Protocol pinned at 67d4a59](https://github.com/webtilians/principiodelTodo/blob/67d4a59131042c3698093354debeed93a7ff0e62/docs/MAM_S1_PROTOCOL.md)
· [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/49905815676)
· [Validation](https://github.com/webtilians/principiodelTodo/actions/runs/49905902225)

The preflight and validation each passed seven unit tests. Both printed
manifest `85ac71dc64c49b318bfe7458b05be9a8de9d2d7f12dda3c26626e5a963d220e1`.
Response digest `817ea6cde80f1f5d01d5fd290a7821c123d961f846682e00e29dbc03928a99e3`.
Reported model: gpt-5.6-luna. The Actions job completed, the scientific
gate failed. No DEV packets downloaded, no production memories changed.

| Frozen check | Result | Required |
|---|---:|---:|
| Valid single-letter outputs | 168/168 | 168/168 |
| Correct choices | 161/168 | 168/168 |
| Items correct across all 14 presentations | 7/12 | 12/12 |
| Exact two-claim partitions | 12/12 | 12/12 |
| Exact intact single claims | 12/12 | 12/12 |

Choice accuracy was 95.8% across correlated presentations. Five of twelve
underlying items had at least one error. The format issue seen in R2-I
did not recur. Different examples and contracts preclude a direct
improvement claim. These 24 synthetic partitions demonstrate the extraction
contract only on the sampled cases, not on narrative DEV.

## Descriptive error audit

[Archived responses only](https://github.com/webtilians/principiodelTodo/actions/runs/49906344844).
Zero-based prompt IDs. Meanings refer to the displayed order.

| Prompt | Item | Reversed | Mapping | Expected | Selected |
|---:|---:|---|---:|---|---|
| 25 | 1 | yes | 4 | first | both |
| 65 | 4 | yes | 2 | second | both |
| 67 | 4 | yes | 4 | second | both |
| 81 | 5 | yes | 4 | first | second |
| 116 | 8 | no | 4 | first | both |
| 127 | 9 | no | 1 | second | both |
| 137 | 9 | yes | 4 | first | both |

All seven occurred on single-target questions (77/84 correct). Both and
neither were correct throughout (84/84 combined). Six errors selected both.
Mapping 4 (A second, B both, C neither, D first) accounts for 5/24 errors
within that mapping versus 2/144 elsewhere. This post-hoc concentration
does not establish causality. No answers were repaired or rerun.

For a separate preregistered experiment, evaluate extraction independently
from decision-making. Compare direct per-excerpt booleans with the mapping
task on fresh synthetic items, tracking extra selections separately. Keep
the existing DEV gate closed.
