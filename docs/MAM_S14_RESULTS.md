# MAM-S1.4 | Both synthetic panels passed after evidence checks

[Preregistration](https://github.com/webtilians/principiodelTodo/blob/b00f3771852c3e98ee47133a62312fffcafd1f7c/docs/MAM_S14_PROTOCOL.md)
· [17 tests and freeze](https://github.com/webtilians/principiodelTodo/actions/runs/50045079635)
· [Inference](https://github.com/webtilians/principiodelTodo/actions/runs/50045174286)
· [Archived replay](https://github.com/webtilians/principiodelTodo/actions/runs/50045546350)

Pinned code 250ef6857fd291591aac546e8cd00c08430a84cb. Both jobs used the
frozen prompts. Replaying the saved answers reproduced both verdicts.
This is one inference run, not an independent replication.

| Panel | Raw | Checked | Wrong retirements | Missed details | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 144/144 | 144/144 | 0 | 0 | 34528 | 64.741 |
| Fresh | 190/192 | 192/192 | 0 | 0 | 48574 | 85.765 |

## Protection

No prior reader was changed. The archived S1.2 replay retained 48/48
known links, 24/24 independent labels and 21/24 and 20/24 abstentions
in C and D respectively. This checks the old implementation only.

The new reader retained every S1.3 success by key (96 pending and 42
links). All six missed links were fixed. No previously successful flip
or stable order pair was lost. Checked order discrepancies fell from
two to zero. Five rebuilds per simulated withdrawal on both panels.
The reader instruction and evidence check changed together, so this
cannot identify the isolated cause of the six repairs.

## Fresh scenarios

| Condition | Checked |
|---|---:|
| Three phrasings crossed with both venues and both orders | 72/72 |
| Shared venue plus distinguishing weekday | 24/24 |
| Explicit corrections after conflict | 24/24 |
| Clarification after intervening turns | 24/24 |
| Ambiguity, shared venue alone, irrelevant updates, conflict | 48/48 |

No checked disagreement by phrasing or order. Both raw errors occurred
on the same ambiguous lesson at Cedar Manor. Luna selected r18 and then
r3 as order reversed. Both candidates shared the quoted venue, so the
guard kept the detail pending in both presentations. It cannot guarantee
relevance when an unrelated update quotes a unique venue.

These are six new underlying scenarios and twelve historical scenarios,
not 336 independent trials. Facts and candidate events are supplied.
Conversation histories are simulated. The independent note is protected
by construction. No real retrieval, production deletion, arbitrary
language, or DEV inference was tested. Keep these panels as regression
fixtures. Next independently test unsegmented conversations with unseen
candidates, distractors and multiple plausible events before promotion.

## SHA-256

* Historical inputs e4fb5380069cba1c4f8e28f2845a67902b29b0a0b2e8208408a1d81c29c539ea
* Fresh inputs d79de4b3ac96187664d3e7b94868cc022a8042c89e3c412bc5b7df66e09544a2
* Historical outputs 66a6f04de1008afc9de2ec69617830d628e950b0ba9ed89b87850da09967908d
* Fresh outputs a5ddcb48fdf799db1fb04e591c5298bbb67160b245f37f6ba5095db4a223cd0b
