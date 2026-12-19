# MAM-BETA-1 | Activation, reversion and the opt-in pilot

Protocol: [MAM_BETA1_PROTOCOL_2026-12-19.md](MAM_BETA1_PROTOCOL_2026-12-19.md). Nothing here has been switched on:
no server, desktop or account has the flag, and nothing was deployed. Every step below needs Enrique's yes.

## What switching it on does

`INFINITO_MAM_BETA1=shadow` makes `AgentMemory` copy each memory that `remember` has just written into a queue in the
same process; one background thread feeds the copies to the isolated S1.16-D reader
(`src/infinito3/mam_beta1_reader.py`) and keeps its states in RAM for at most 24 h. Tool answers, stored rows,
ranking, supersession and forgetting are unchanged (tests `test_flag_on_changes_no_answer_and_no_stored_row`,
`test_flag_off_*`). Without a provider every model step is recorded as an abstention: on a server, that is all the
shadow can do, because no network client is shipped and none may be added without authorization.

| Where | Variables | Who gets a shadow |
|---|---|---|
| Local memory (`infinito-mcp`, `INFINITO_LOCAL_MEMORY` on) | `INFINITO_MAM_BETA1=shadow` | that computer's memory |
| Server (`remote.py`, signed-in accounts) | `INFINITO_MAM_BETA1=shadow` and `INFINITO_MAM_BETA1_ACCOUNTS=<Enrique's account>` | only the listed accounts; never Teams spaces or private addresses |

## Reversion

Remove `INFINITO_MAM_BETA1` (or set it to anything but `shadow`) and restart the process. The next write purges
whatever the shadow held, and a restart drops it in any case: nothing was ever on disk. Removing an account from
`INFINITO_MAM_BETA1_ACCOUNTS` stops new copies for it; its states expire within 24 h, or at once on restart. Deleting
an account (`Accounts.remove`) drops its scope immediately. No data migration exists to undo.

## Local pilot, step by step (needs Enrique's yes; prepared, not run)

1. Use a worktree of this branch and a test memory, not the server's: `INFINITO_MEMORY_DB=<path to a copy or a new
   file>`. Real memories on the server never leave it for this pilot.
2. Measure overhead first: `python -m observatory.mam_beta1_bench` (gate G4: tap p95 ≤ 2 ms).
3. Start the local server with `INFINITO_MAM_BETA1=shadow` and use it normally for at least a week of sessions,
   including corrections, references back ("that one", "the second"), two subjects at once and compound names
   (Tienda Mar / Tienda Mar Este: the known S1.17 failure).
4. Provider. Without one, the pilot measures volumes, sessions, abstentions and overhead only. With one, an operator
   calls `mam_beta1.set_provider(callable)` in the same process. That callable decides where the text goes, so it
   needs Enrique's written authorization naming the provider, the model and the daily cap (the budgets cap calls at
   200 and tokens at 150,000 a day). gpt-5.6-luna, the model of the S1.16 results, is a third party; a local model
   keeps data on the PC but is not the model D was measured with, and results must say so.
5. Read `mam_beta1.shadow().aggregate()` (counts and timings only) and record it with the date.
6. Blind review, by Enrique, on Enrique's own data: from `mam_beta1.shadow().cases("local")` build the packet with the same
   rule as `observatory/mam_beta1_compare.py` (`review_packet`): every disagreement between D and the latest-wins
   proxy and a 20% sample of agreements (at least 10), shuffled, answers shown as A and B. Keep the packet on the PC;
   it holds private words. Score each case correct, wrong or unsure before opening the key.
7. Report against the gates of the protocol, including "insufficient evidence" (fewer than 30 tracked states) and
   the stop rule (extraction valid in under 5% of sessions).

## Server pilot (needs Enrique's yes, a deploy decision and, for any model, an authorization)

Same variables on the server, only Enrique's account listed. With no provider it records abstentions and volumes;
nothing leaves the process. A deploy is a separate decision and is not part of this task.
