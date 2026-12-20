# S10 DEV — C8 in shadow beside the hook, and the instruction route

Protocol: [ADAPTIVE_CONTEXT_S10_PROTOCOL.md](ADAPTIVE_CONTEXT_S10_PROTOCOL.md), merged in #406. This is step 1 of its
order: the code, its tests and DEV. Nothing was deployed. No server, account or real memory has the flag. DEV used a
local server, two test accounts with generated passwords, synthetic memories and the real hook. It never read or
wrote the maintainer's memory, session or server. Every later step needs the maintainer's yes: the deploy, the opt-in
and backfill, each period switch and the end.

No success rate is computed on DEV. The review below is driven by a seeded stand-in only to show that the page works.

## What was built

| Where | What |
|---|---|
| `src/infinito3/adaptive_shadow.py` (new) | the shadow, the arms, the sealed trial file, the reservoir, the aggregates, measurement A, the gates' arithmetic, the review page and period 2's middleware |
| `src/infinito3/remote.py` | `SealedMemories(adaptive=True)` for the accounts' memories only; the trial opened inside `use`, written after the image; `recall` hands the hook's calls to the shadow; `TextsFor` middleware when the flag is on |
| `src/infinito3/mcp_server.py` | `AgentMemory(accepted_kinds=None)`: an opted-in account's memory accepts `status` in period 2; everyone else's is unchanged |
| `src/infinito3/remote_memory.py` | `/memory?view=sombra` and its four forms, only for an opted-in account; the guidelines page shows the instructions that account's apps receive |
| `tests/test_adaptive_shadow_v3.py` (new) | 23 tests: the protocol's functional checks and one end-to-end run over the server with the real hook |
| `observatory/s10_dev.py` (new) | this DEV |

Unchanged, as the protocol requires: `adaptive_context.py`, the S1–S9 modules, `SensitiveInformationFilter`, the
Teams files, `remote_keys.py`, `remote_backup.PERSON_FILES` and the hook in `remote_client.py`.

## Switching it on, and off

| Variable | Value | Effect |
|---|---|---|
| `INFINITO_ADAPTIVE_SHADOW` | `on` | the trial exists; anything else, or unset, is master |
| `INFINITO_ADAPTIVE_SHADOW_ACCOUNTS` | one account name | the only account in the trial |
| `INFINITO_ADAPTIVE_SHADOW_PERIOD` | `1` | period 1: the shadow collects; every text is master's |
| | `2` | period 2: the shadow collects; that account's texts ask for kind and project, and `status` is accepted |
| | `review` (any other value) | between periods: nothing is collected, texts are master's, ended periods can be reviewed |
| | `end` | the last step: nothing is collected, the cache is no longer written, the page offers to end the trial |

The flag is read when the server builds its app (the middleware) and on every request. A switch of period is a change
of the variable and a restart. The first request after it closes the period that was being collected and opens the
new one; going back to a period that ended reopens it once, for the protocol's one extension.

Switching the trial off is removing the three variables and restarting. That stops new entries at once. The file and
the cache stay until the end step, so a period can still be reviewed.

**The steps, for the operator** (each needs the maintainer's yes):

1. Deploy with the three variables, `PERIOD=1`, and restart.
2. On `/memory?view=sombra`, press "Preparar la caché". The page records the backfill's time and the memory count.
3. After period 1's 14 days and 150 shadowed message calls, set `PERIOD=review`, restart, and review on the same page.
4. Set `PERIOD=2`, restart, run it, then `review` again.
5. Copy the summary from the page into the report. Set `PERIOD=end`, restart, press "Terminar la prueba": the file is
   deleted and the cache dropped from the image. Then remove the variables and restart: period 2's texts are gone.

## Implementation notes, fixed before data

These are choices the protocol left open. None changes an arm, a gate or a text.

- **Rows kept.** Each period keeps its last 3,000 message calls as rows of numbers (sizes, overlaps, timings, cache
  hits). The aggregates are computed from them. A period of 28 days at the expected rate stays well under this.
- **The reservoir entry** also keeps whether its call was a first message, so the review's results can be split by it.
- **Algorithm R** draws with `random.Random(f"{seed}:{n}")`, where the seed is a fresh secret per period and `n` is the
  count of eligible calls. An entry is eligible if its three sets differ and the filter does not refuse its query.
- **M's characters** are the recall answer's characters plus the hook's header, and the pending block's on a first
  message. They are reported, not gated.
- **The backfill** runs from the review page, in a write, as "the operator's step at opt-in".
- **Timings.** `shadow_ms` covers C8, R and the cache-hit count. The trial file's read and write are timed apart. The
  summary also reports `shadow_bound_p95`, the sum of the three p95s, as an upper bound on what the hook's call pays.
- **A forget whose trial file then fails to write** removes the file, so no entry can outlive a memory it lists.

## DEV

`python observatory/s10_dev.py --out docs/ADAPTIVE_CONTEXT_S10_DEV.json --model <potion-multilingual-int8>`

The model folder was read only. The script:

1. Writes synthetic memories for 8 projects to a test account, with the trial off, as on a real account before its
   opt-in. It also adds one guideline, so that the room is smaller than `HOOK_CHARS`.
2. Starts the server with the flag unset (master). It signs the real hook in as `INFINITO on <computer>` through a
   test session file, and runs it in its own process, as Claude Code does, on 12 messages.
3. Restarts the server with the trial on, presses the backfill button, and runs the real hook on 30 messages: five
   sessions of six, each first message with its pending call.
4. Checks the arms, identity and budget; signs in INFINITO Desktop and an MCP app; forgets; expires an entry; switches to
   period 2; reviews both periods on the page; ends the trial.

### Results: 27 of 27 checks passed

The full output is [ADAPTIVE_CONTEXT_S10_DEV.json](ADAPTIVE_CONTEXT_S10_DEV.json): every check with its detail, and
the trial's own summary before the review. It holds counts and timings only, and the computer's name is replaced.

| Protocol item | DEV check | Result |
|---|---|---|
| G0, off means off | with the flag unset: no trial file, no cache table | pass |
| G1, no visible effect | the real hook's output on 12 messages, byte for byte, against master's server | 12 of 12 identical |
| | the account's memory rows, before and after period 1's traffic | identical; only `meaning_cache` added |
| Matching and joining | the hook's 30 message calls shadowed; its 5 pending calls joined to their message call | 30 of 30; 5 of 5 |
| App names | registered names of the account's apps, against the rule | only `INFINITO on <computer>` matches; `INFINITO Desktop en <computer>` and `Prueba DEV` do not |
| | INFINITO Desktop's recall calls, with the hook's exact arguments, and an MCP app's | not shadowed |
| Arms | C8 (`select`), R (`rag`) and M (the recall answer, pending added) recomputed from the image for every kept entry | 29 of 29 equal |
| Budget | room after a 132-character guidelines block: 9,000 − 134 = 8,866; every C8 and R packet within it | pass |
| Filter | a message with a PIN: counted as refused, never kept | pass |
| G3, forget | an MCP app forgets a memory listed by 9 entries | 9 dropped before forget answered |
| Expiry | an entry dated 31 days back | dropped at the next write |
| Sealed file | no query or memory words in its bytes; absent for the other account; not in `PERSON_FILES` | pass |
| G1b, period 2 | the account's apps get the three texts and may store `status`; the other account gets master's and is refused | pass |
| | period 2 collects apart: 12 message calls, 2 joined | pass |
| Measurement A | 4 new memories by an app per period, counted with their shares; the merge in period 2 is excluded | pass |
| Review | both periods rated on the page by the stand-in (31 entries), keys revealed only after all were rated | pass |
| End | `PERIOD=end`, "Terminar la prueba": file deleted, cache dropped from the image | pass |
| G4, cost | shadow p95 at most 150 ms; the cache's part of a write at most 10 ms at p95 | 27.0 ms; 1.3 ms |

**Costs on DEV** (254 active memories, the real model, a laptop; not the server):

| | Period 1 | Period 2 |
|---|---|---|
| answer (`recall` itself), p50 / p95 | 5.0 / 6.4 ms | 4.4 / 7.1 ms |
| C8, p50 / p95 | 10.0 / 11.4 ms | 10.2 / 11.4 ms |
| R, p50 / p95 | 8.6 / 10.0 ms | 8.9 / 9.7 ms |
| shadow (C8, R and the cache count), p50 / p95 | 23.4 / 26.3 ms | 23.9 / 27.0 ms |
| trial file read / write, p95 | 9.1 / 6.9 ms | 8.9 / 7.3 ms |
| bound on what the hook's call pays, p95 | 42.3 ms | 43.2 ms |
| cache's part of a write, p95 | 1.3 ms (4 writes) | 0.8 ms (4 writes) |

- The backfill took 205 ms for 254 memories (0.8 ms per memory at p50, 1.2 ms at p95).
- The real hook's process time, start to answer, had a p50 of 489 ms against master's server and 548 ms with the
  trial on. Most of it is starting Python; the two runs were minutes apart on a busy laptop, so the difference is
  noise plus the bound above.

**What the packets looked like on DEV.** This is synthetic data, so it is not a result. M carried 22.4 memories on
average in about 3,470 characters: `recall` returns 20, plus what it joins. C8 and R filled about 8,850 of the 8,866
characters with about 106 memories each. C8 held 21.3 of M's memories, and 98 of R's 106. So all three sets differed
on every call, and every call was eligible for the sample. Period 1 tests C8 against what the hook delivers today, and
that includes this difference in size.

### Tests

- `tests/test_adaptive_shadow_v3.py`: 23 passed with numpy, the MCP SDK and cryptography. Without the SDK and
  cryptography, 8 passed and 15 skipped, as in the `infinito3` CI job.
- `python -m pytest tests/test_*v3.py` on this Windows laptop, with numpy and the MCP SDK: 2,045 passed, 29 failed
  and 1 collection error. 28 of the failures and the error also occur on master (2d9e28d) on this machine. They come
  from the environment: no `tzdata` for `ZoneInfo`, subprocesses that do not see the borrowed SDK, and the desktop
  tests. The 29th, `test_mam_beta1_v3.py::test_excluded_writes_never_reach_the_shadow`, compares two timestamps taken
  milliseconds apart. It failed once under load, while DEV ran beside it, and it passes alone on this branch and with
  this file. CI on Linux is the gate (G5).
- The Teams and keys tests, and `SensitiveInformationFilter`, are unchanged.

## What this changes

Nothing is switched on. The next step is the maintainer's decision on the deploy (step 2 of the order). The opt-in and
backfill follow (step 3), and then period 1.
