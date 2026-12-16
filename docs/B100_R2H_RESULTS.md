# B100 R2-H | Reject four-way FLAN-T5-base on known DEV

[Protocol pinned before inference](https://github.com/webtilians/principiodelTodo/blob/089da6a09ba95a85b81d003acda035e6efd60107/docs/B100_R2H_PROTOCOL.md)
· [Freeze, 40 tests and dry run](https://github.com/webtilians/principiodelTodo/actions/runs/49852457835)
· [Blind comparison and scoring](https://github.com/webtilians/principiodelTodo/actions/runs/49852564727)

The scoring job reproduced the frozen manifest
`8488308e3362238d12e0a88bf0cdf0f4aa49ce97fc0d2d8db57f5ec4fccf935a`.
Answer digest `2182f462e376fd644de0ff3da71afc041c66ade0f064be815ce1266e3fbf0019`.

All 325 pairs received C (both) in both orders. This passes order stability
trivially. With fixed answer codes we cannot separate a preference for C
from a preference for selecting both or a failure to follow the task.

| Direct pair group | Correct in both orders |
|---|---:|
| Synthetic | 3/12 |
| Neither | 0/258 |
| One only | 0/14 |
| Both | 17/17 |
| Ambiguous | 24 unscored |

Of 960 children, 490 were paired and all selected. The other 470 inherited
the archived parent decision. No disputed votes. Final opposite pairs 0/14
versus 7/14 in R2-G with quotes. Parents 143 and 155 remain in interval scoring.

| Cohort | Missed REMOVE | Damaged KEEP | New damage vs R2-G whole |
|---|---:|---:|---:|
| 0054 | 0 | 91 | 91 |
| 0067 mixed | 0 | 13 | 8 |
| 0067 controls | 17 | 51 | 33 |
| 0069 | 0 | 59 | 59 |
| All | 17 | 214 | 191 |

183 new control damages, zero new misses. Only the both and order gates
passed. Synthetic failure makes these DEV numbers diagnostic only.
No stored memory changed. No inference about Luna or MAM.

Before another DEV run, use a synthetic-only check rotating the answer
mapping independently of sibling order. Score semantic decisions after
decoding each mapping. Stop before DEV if the reader collapses again.
