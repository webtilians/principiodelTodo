# B100 R2-G | Target attribution on frozen DEV

[Protocol](B100_R2G_PROTOCOL.md) · [Diagnostic protocol](B100_R2G_CHECK.md)

## FLAN-T5-small

[Inference](https://github.com/webtilians/principiodelTodo/actions/runs/49847609801)
and [scoring](https://github.com/webtilians/principiodelTodo/actions/runs/49847999817).
Revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab.
Predictions digest 474ff4ba8d7705db7104700dfc482364ea07814257775fc7252e4f35c7f95174.

Reject. All 960 contextual decisions were KEEP. All 72 agreed REMOVE
intervals were missed (13 mixed, 57 other 0067, one each in 0054 and 0069).
There was no opportunity to test quote quality. Zero damage here is trivial.

There are 14 opposite sibling pairs across 11 mixed parents. Two parents,
143 and 155, remain in interval scoring but lack an eligible pair.
Small resolved zero pairs. In a post-hoc ranking check the REMOVE child
had a higher yes-minus-no logit than its KEEP sibling in 7/14 isolated and
6/14 contextual comparisons. The whole parent ties by construction.
Pairs within parents are dependent. These counts do not estimate generalization.

## FLAN-T5-base diagnostic

[Inference and synthetic controls](https://github.com/webtilians/principiodelTodo/actions/runs/49848128375)
and [scoring with 37 tests](https://github.com/webtilians/principiodelTodo/actions/runs/49849295296).
Revision 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2.
Predictions digest e00439b5ab5d9bd7694d6b8afe45a60756ee541e925fa760aab0c60a03bf0a0e.
Both readers fail the literal check. Small accepted 2/6 positives and
4/6 negatives. Base accepted 6/6 positives and 4/6 negatives.

Each cell below is missed REMOVE / damaged KEEP intervals. Correct pairs
require selecting only the REMOVE child. No real memory was modified.

| Base arm | Mixed | Other 0067 | 0054 | 0069 | Total | Correct pairs |
|---|---:|---:|---:|---:|---:|---:|
| Whole | 8/5 | 32/18 | 0/0 | 0/0 | 40/23 | 0/14 |
| Isolated | 8/6 | 32/28 | 0/0 | 0/0 | 40/34 | 3/14 |
| Context | 0/13 | 22/51 | 0/79 | 0/43 | 22/186 | 0/14 |
| Context plus quote | 7/4 | 34/5 | 1/7 | 1/5 | 43/21 | 7/14 |

Reject. Only 53 of 340 contextual positives provided a unique literal
target quote. The gate resolved 7 pairs, reversed 2, selected both in 2
and neither in 3. Four of 11 eligible parents had every pair correct.
Mixed errors remain at 11 versus 8 historically. Against whole, controls
introduce 6 new misses and 15 new damages despite net damage dropping.
The quote prompt sees only the target. Its effect combines a second model
pass, removal of context and literal matching. A valid substring can still
be irrelevant.

Context selected both siblings in every pair despite ranking the REMOVE
sibling higher in 11/14 pairs (isolated 9/14). This motivates a blinded
relative-choice test with both/neither options and reversed presentation.
Test literal and same-label controls before DEV. Never force one deletion
per pair. Preserve the independent Luna 20/40 control and fresh DEV requirement.
