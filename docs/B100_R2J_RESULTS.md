# B100 R2-J | Structured response contract: results

[Protocol and freeze 5510e90](https://github.com/webtilians/principiodelTodo/blob/5510e90602754ae1d9afada402c8006ab11d4da0/docs/B100_R2J_PROTOCOL.md)
· [Run](https://github.com/webtilians/principiodelTodo/actions/runs/51071413733)
(single run, 504 gpt-5.6-luna calls, no retries). Manifest digest
`a278329452f7cdb27a4e2c2a16c5a503927421c890f31397969f2a80d716877f` matched.
Tokens: 81,956 in, 7,921 out. Spend cap 5 EUR; the bill was not read from the provider.

## Frozen verdict: not passed

| Gate | Result |
|---|---|
| G0 integrity | pass: manifest matched, 504 calls recorded |
| G1 contract | pass: 504/504 valid, 0 inconsistent, 0 API errors |
| G2 part A | fail: 155/168 correct, 7/12 items perfect |
| G3 part B | fail: 331/336 correct, 21/24 items perfect |

Wilson 95%: part A 0.872-0.954, part B 0.966-0.994. Letters and printed lines were
spread evenly in both parts (A 40/45/39/44; lines 41/41/48/38 in part A), so there is
no constant-letter or position collapse.

## What the contract changed

Nothing about correctness on the R2-I prompts. Part A gives 155/168 (92.3%), the same
count as the post hoc exact-option diagnostic on the old free-text answers, with 7/12
perfect items instead of 8/12. The R2-I zero was a format artifact, as suspected: the
structured contract removes it (0 invalid) but does not remove the errors.

## Where the errors are

18 errors in 504 calls, 17 of them choose "both":

- Part A (13): first only -> both 7, neither -> both 4, second only -> both 2.
- Part B (5): neither -> both 3, second only -> both 1, second only -> first only 1.
- By axis: letter rotation 10, meaning rotation 7, baseline 1. No axis is clean.
- Items with errors: A items 3, 4, 8, 9, 11 (item 8, "I own a red car." as first only,
  fails 6/14); B items 1, 3 and 9 (three of the 24).

The items that fail are the same kind as in R2-I: a statement supported by one sibling
is judged as supported by both.

## Reading under the protocol

G1 passed and G2/G3 failed, so under the frozen decision table: do not tune the prompt
and do not rerun. The errors concentrate on "both", which is recorded as a reader
limitation of gpt-5.6-luna on this task. With a clean format the reader still
over-attributes support to the second sibling. The plan moves to the write-time fact
separation route (MAM-S1, hypothesis of 2026-12-17) instead of a DEV paired-choice run.

Limits: 24+12 synthetic items, dependent variations of 36 base cases; one model, one
run, temperature 0; part B was written by the same agent that wrote the protocol.
Nothing here says anything about DEV, Lite or production, and no label from DEV was used.
