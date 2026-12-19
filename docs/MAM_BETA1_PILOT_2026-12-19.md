# MAM-BETA-1 | Activation, reversion and the opt-in pilot

Protocol: [MAM_BETA1_PROTOCOL_2026-12-19.md](MAM_BETA1_PROTOCOL_2026-12-19.md). No server or account has the flag
and nothing was deployed. Every step below needs Enrique's yes, given for the local pilot on 2026-12-19, which runs
as described in "The local pilot as started".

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

## Local pilot, step by step (Enrique's yes on 2026-12-19)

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

## The local pilot as started (2026-12-19)

**Stopped on 2026-12-19 at 18:45 by the protocol's extraction rule: no valid extraction in 21 real writes.
Results: [MAM_BETA1_RESULTS_2026-12-19.md](MAM_BETA1_RESULTS_2026-12-19.md).**

Enrique's decisions in the chat, 2026-12-19: the provider is **llama3.1:8b through Ollama on this PC** (digest
`46e0c10c039e…`, loopback only), at most **200 calls and 150,000 tokens a day**; the test memory is used only from
its own folder. Nothing leaves the PC. llama3.1:8b is not the model D was measured with (gpt-5.6-luna): every result
of this pilot says so.

`observatory/mam_beta1_pilot.py serve --data DIR` is the server a client starts (stdio). It runs this checkout's
`src/infinito3` on a new test memory `DIR/memory.db`, with the flag on, no vault and no OpenClaw, and sets the
provider. `status --data DIR` sums what the sessions saved: counts only, with the two rules of the protocol
("insufficient evidence" under 30 tracked states; the stop rule on extraction).

Where it differs from the protocol, and why:
- **Saved on the PC.** The shadow keeps its states in RAM and each client session is its own process, so the pilot
  saves at most every 15 s and at exit `DIR/aggregates/<run>.json` (counts and timings) and `DIR/cases/<run>.json`
  (tracked states with their messages, for step 6). Forgetting reaches those files: the cases built from a deleted
  memory are removed before the delete returns, and each save drops cases whose memories are gone.
- **Daily cap over sessions.** The protocol's budgets are per process; `DIR/ledger/<day>.jsonl` (time and tokens per
  call) makes 200 calls and 150,000 tokens a cap for the day across sessions.
- **Adapter.** Ollama's chat API with `format: json` (without it llama3.1:8b wraps D's JSON in prose and every
  answer is invalid), temperature 0, seed 2320, `num_ctx` 8192; an answer that fills the window counts as cut. The
  model is loaded when a session starts and kept 30 min.
- **30 s per decision** instead of the protocol's 2 s, for this pilot only: Enrique's decision on 2026-12-19, after
  2 of the first 7 extractions timed out, at least one while the model was loading again (~10 s) after nearly four
  hours unused. Those abstentions measured the PC, not D, and the shadow works in the background, so the limit
  never delays a write. Each run's saved aggregate records the limit it ran with: the first run (20261219T134054)
  had 2 s, and the report keeps it apart.
- The stop rule is counted per client session (a run with at least one valid extraction), the closest unit the
  aggregates have to the protocol's sessions.

Setup on Enrique's PC: the code is a detached worktree at `~/.infinito/mam_beta1_pilot/code`, at the commit that
added the launcher; the data are in `~/.infinito/mam_beta1_pilot/data`; the folder `%USERPROFILE%\infinito-piloto`
has a `.mcp.json` with the server `infinito-piloto` (run with `~/.infinito/venv`'s Python) and a `CLAUDE.md` that
tells agents to use only that memory there. Stopping: delete that `.mcp.json`; deleting
`~/.infinito/mam_beta1_pilot/data` removes everything the pilot saved.

Smoke test before starting (2026-12-19, throwaway memory): the server lists the memory tools and no vault tools;
`remember` answers in 4–98 ms; the shadow asked the model 3 times (774 tokens, all in the ledger, no words);
`forget` deleted the memory. On six synthetic messages llama3.1:8b gave an extraction D accepts for 3 (one in
Spanish) and D refused the other 3 (compound names, a clause it cannot ground, a single appointment).

## Server pilot (needs Enrique's yes, a deploy decision and, for any model, an authorization)

Same variables on the server, only Enrique's account listed. With no provider it records abstentions and volumes;
nothing leaves the process. A deploy is a separate decision and is not part of this task.
