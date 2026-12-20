# MAM-BETA-1 | First delivery: isolated D, shadow off by default, parity and safety

**S1.16-D now runs in shadow beside the memory, off by default, with zero visible effect in tests and a tap that
costs 0.035 ms (p95).** The transcription takes the same decisions as #388 on every synthetic case built from
#388's own sources (P1), and with it the unchanged #388 audit rebuilds all 14 archived panels exactly, three
passes, every arm, including D's published 3,647/3,846 and 78/78 direct (P2). On the 300 synthetic turns of
`multi`, `single` and `dual`, D gets the tracked state right on 244 and never binds a wrong venue (its misses are
all abstentions or pending alternatives), while the current memory keeps 297 messages and returns all of them, gold
included, in packets of about 600 tokens at most; an answer-level comparison of the current memory needs a model,
and these are the cases D was developed on, so no result here is an improvement claim. The local pilot on Enrique's
PC (llama3.1:8b, 21 real writes) was stopped the same day by the protocol's extraction rule: no write gave a valid
extraction, which points to ordinary memories not having S1.16's shape. Nothing was switched on or deployed.

[Protocol](MAM_BETA1_PROTOCOL_2026-12-19.md) (frozen in its own commit before any code) ·
[Manifest](MAM_BETA1_MANIFEST_2026-12-19.json) · [Activation, reversion and pilot](MAM_BETA1_PILOT_2026-12-19.md)

## What was built

- `src/infinito3/mam_beta1_reader.py`: the functions arm D executes, transcribed from 11 files of the S1.2–S1.16
  chain at `e2e4b4b`, standard library only. No case bank, label, fixture, file read or model client of the chain.
- `src/infinito3/mam_beta1.py`: the shadow. Flag `INFINITO_MAM_BETA1=shadow`; on the server also
  `INFINITO_MAM_BETA1_ACCOUNTS`. Bounded queue, one FIFO worker, states in RAM for 24 h, sessions by account, app,
  project and a 30-minute gap, budgets, abstentions by reason, aggregate counts with no words or ids.
- Hooks, 45 changed lines in four files: `AgentMemory.remember` hands the record it just wrote to the tap
  (`_to_shadow`); `SQLiteCognitiveMemoryStore.purge` calls `on_purge` before returning; the signed-in accounts'
  `SealedMemories` (not Teams, not private addresses) attaches the shadow when the flag is on; `Accounts.remove`
  drops the account's scope. With the flag off, the module is not even imported.
- `observatory/mam_beta1_parity.py` (P1, P2), `observatory/mam_beta1_compare.py` (offline comparison and blind
  review packet), `observatory/mam_beta1_bench.py` (G4), `tests/test_mam_beta1_v3.py` (25 tests).

## Parity

**P1, differential: identical.** The #388 code was read from git objects (`git cat-file`) and its 17 listed files
matched the manifest's SHA-256. The 11 panels #388 builds from its own sources (multi, raw, probe, new,
interruption, scope, dispute, restored, contrast, single, dual; old, fresh and dialogue need earlier artifacts and
are left to P2) were split, as #388 does, into one session run per conversation length: 14 groups (multi/7, raw/5,
probe/5, new/5, interruption/8, scope/7, dispute/8, restored/8, contrast/8, single/6, single/7, single/8, single/9,
dual/9). Each group ran with five seeds of a deterministic stub model three ways: the #388 driver with the #388
router, the #388 driver with the transcription, and the transcription's own driver (`step`):

| Runs | Tracks | Steps | Prompts | Direct | Hold | Pre | Post | Bypass | Blocked | Invalid | Mismatches |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 70 | 600 | 3,639 | 2,249 | 105 | 241 | 1,321 | 928 | 1,044 | 13 | 671 | 0 |

Plus function-level probes: every keyword of D's patterns before, inside and after a relation, in a second clause
about another subject, with no binding, a binding and pending alternatives, each planned and decided with six
answers by both routers: 59,616 probes (3,756 routed direct, 18,360 pre, 37,500 post), 0 mismatches.

Sensitivity: P1 must fail when the transcription is wrong. Mutating one alternative of a pattern in the copy made
P1 fail for EXCLUSIVE ("solo" removed: 9 of 50 runs differ), for `foreign` on one turn (10 of 50) and, after the
second-clause probes were added, for BLOCK ("maybe|perhaps" removed: 24 probes differ). These mutation runs used
the earlier panel set (10 panels, 50 runs), before single and dual were split by length. Before the second-clause
probes, BLOCK mutations went unnoticed: on the panels, RELATION's full match already rejects those words inside the
bound clause. The remaining mutations of the planned set were stopped to leave the CPU to another session's timing
run (S8).

**P2, archive: identical.** The 28 artifacts of the manifest (synthetic, 641,401 bytes zipped, 110 JSON files and
nothing else once extracted) were downloaded from Actions runs 50170543323 (`s113-verified-inputs`), 50170902371
(`s113-*`) and 50333735928 (`trial16-*`) on 2026-12-19, into the layout of #388's own audit workflow; the 14
`s116.json` matched the manifest's SHA-256. `python -I observatory/mam_beta1_parity.py p2 --artifacts DIR` then ran
the unchanged #388 audit (`scripts/mam_s116_audit.audit`, read from git objects at `e2e4b4b`) with arm D's router
replaced by the transcription. The audit replays every logged model answer, checks each prompt's digest, and asserts
that each rebuilt run equals the archive for all five arms and that the metrics match. It passed (exit 0, 42 s,
stderr empty; a second run gave byte-identical output). D's figures rebuilt by the transcription:

| Pass | Score | of | Direct correct | Mixed histories whole | Gains / losses vs C | Calls | Tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,217 | 1,282 | 26/26 | 6/12 | 2 / 0 | 1,090 | 370,466 |
| 2 | 1,215 | 1,282 | 26/26 | 6/12 | 1 / 0 | 1,089 | 370,009 |
| 3 | 1,215 | 1,282 | 26/26 | 6/12 | 2 / 0 | 1,089 | 370,006 |
| All | 3,647 | 3,846 | 78/78 | | 5 / 0 | 3,268 | 1,110,481 |

These are the S1.16 results, reproduced, not new evidence: same synthetic cases, same archived model answers.
The control arm's calls for comparison: 1,169, 1,169 and 1,168.

## Safety gates (tests on Windows 11, Python 3.11)

| Gate | Evidence | Result |
|---|---|---|
| G0 flag off | nothing attached, `on_purge` unset; in a fresh process with the flag unset, the module is never imported and no thread exists | pass |
| G1 zero visible effect | the same script (plain and work memories, a secret, a question, a duplicate, `remember_many`, `recall`, `list_memories`, `overview`, `forget` with keep) gives identical answers and stored rows with the flag on (provider answering) and off | pass |
| G2 zero leaks | logs at DEBUG and the aggregate contain none of the input words, quotes or ids; only the memory's own files appear on disk; no network code | pass |
| G3 forget | a forgotten memory's derived state is gone when `forget` returns; flag off, expiry and account removal empty the shadow | pass |
| G4 bounded | a stuck provider and a 2-item queue never block a write; tap p95 0.035 ms over 1,000 writes on Enrique's PC (limit 2 ms); `remember` p95 16.3 ms on vs 16.7 ms off | pass |

Network failures and timeouts are abstentions; budgets cap calls; excluded writes (photo, device observation,
reinforcement) never reach the shadow; every kept proof is anchored to the words it cites. Teams spaces and private
addresses never get a tap.

The G4 measurement ran while another session's S8 trial was using the CPU; contention can only have made the tap
look slower.

## Regressions

`python -m pytest tests/test_*v3.py` on this PC, master `138981c` against this branch:
- core dependencies only: master 1,282 passed, 68 skipped, 10 failed; branch 1,304 passed, 70 skipped, the same 10
  failed (all in `test_device_timeline_v3.py`: Windows without the `tzdata` package, as on master);
- server dependencies (`mcp`, `cryptography`, `pykeepass`, plus `tzdata`): master 1,933 passed, 53 skipped;
  branch 1,957 passed, 53 skipped, 0 failed (the 25 new tests minus `test_parity_with_388`, which was deselected
  there because the full P1 above was run on its own).

`python tools/verify_repository_unification.py` (CI runs it only on the unification branch) fails on master and on
this branch alike, on `.github/ISSUE_TEMPLATE/bug_report.md`, a file this change does not touch.

## Offline comparison: run on the synthetic archives

`python -I observatory/mam_beta1_compare.py --artifacts DIR` (exit 0, 5 s) wrote each message of the 40 synthetic
conversations of `multi`, `single` and `dual` (300 turns) through the current memory (`AgentMemory` of this branch,
flag off, one project tag per conversation, a fresh database), and read recall's packet for the tracked detail
after every message. D's decisions come from the same archives P2 rebuilt exactly (arm D, three passes); no model
was called. Labels were used only to score. Pass 1 below; passes 2 and 3 differ only on `dual` (D: 55 instead of 57
correct turns).

**Writing (W).**

| Current flow | | D | |
|---|---:|---|---:|
| Messages kept as active memories | 297/300 | Correct state per turn (the S1.16 check) | 244/300 |
| Refused by the write gate | 3 | Correct binding, turns with a gold event | 113/166 |
| Supersessions | 0 | Correct abstention, turns without one | 131/134 |
| "May disagree" notes | 6 | False associations (bound to a wrong event) | 0 |
| | | Unsupported proofs / changed origins on asides | 0 / 0 |
| | | Turns with pending alternatives kept | 71 |
| | | Turns with no state (extraction failed on one conversation) | 6 |

The current flow stores what was said and leaves the question "which event is this detail attached to now" to
whoever reads the packet. D answers it, and when it fails it fails by holding back: of the 53 gold-event turns it
misses, it said nothing on 22, kept alternatives pending on 28 and had no state on 3; it never named a wrong venue.

**Retrieval (R), question = the tracked detail, budget 2,000 tokens (`PRETOKEN` count).**
- Current flow: every conversation is far below recall's show-everything limit (150 memories), so the packet holds
  every message kept: the message that set the current gold is in it on 166/166 turns, the largest packet measured
  588 to 607 tokens over 12 runs and none exceeds the budget. The same packets carry 780 lines that name another
  candidate venue. Recall@1/3/5 of that message by the store's search order: 23, 139 and 153 of 166; that order
  only decides what is shown once a scope passes 150 memories (then the top 20).
- D: one proof line or the pending alternatives; 158 lines name another candidate (the pending alternatives).

**Answer level, against the latest-wins proxy.** D is right on 244 turns and the proxy on 151: 108 wins and 15
losses for D. The proxy is too weak to stand for the current flow and these figures are not evidence about it: it
names a venue on only 117 of 300 turns (never on `single`, whose messages refer to events without naming the
detail's subject), and that venue is right on 56. Of D's 15 losses, 12 are gold-event turns where D held back
(none or pending) and 3 are the turns of the conversation where D's extraction failed. A fair answer-level
comparison needs a model reading the current packet, which needs an authorized provider: blocked.

**Stability.** D's proof is the same in all three archived passes on 298 of 300 turns. The current flow is
deterministic (packet sizes vary by a few tokens between runs because lines carry ids).

**What this does not show.** These are the S1.16 cases D was developed on, so AGENTS.md's condition for an
improvement claim (data not used to tune the change) is not met, and no claim is made. Applied for orientation only,
the protocol's rule for recommending a visible beta (meant for real data and a blind review) would not be met here
either: 15 losses where it allows at most one, although with no unsupported proof and no false association.

**Blind review packet.** `--review-packet` and `--review-key` wrote 206 cases (all 183 disagreements of pass 1 and
23 of its agreements, 20%), shuffled with seed 2320, answers as A and B. On synthetic data the gold labels already
score every case, so the packet is kept for a human reviewer and is not scored here; the agent that wrote this
report has seen the labels and cannot review it blind.

## Local pilot on Enrique's PC: stopped by the extraction rule (2026-12-19)

Run as the pilot doc describes ("The local pilot as started"): Enrique's own messages, written through `remember`
into a new test memory on the PC, from 13:40 to 17:50 (Madrid) in two Claude Code sessions of the pilot folder. The
provider was the one Enrique authorized, llama3.1:8b through Ollama on loopback (digest `46e0c10c039e…`); it is not
the model D was measured with. Only counts are reported; no message is quoted.

| Run | Limit per decision | Code | Writes | D sessions | Valid extractions | Rejected or abstained, by reason |
|---|---|---|---|---|---|---|
| 20261219T134054 | 2 s | 9f1d165 | 8 | 4 | 0 | timeout 2, schema 2, unsupported inventory triple 2, nonliteral 1, unsupported event 1 |
| 20261219T173802 | 30 s | 3e06c66 | 0 | 0 | 0 | none (no write) |
| 20261219T174142 | 30 s | 3e06c66 | 13 | 2 | 0 | unsupported inventory triple 5, schema 3, unsupported event 3, nonliteral 1, unsafe extension 1 |
| **Total** | | | **21** | **6** | **0** | |

- **Result: no valid extraction in 21 writes and 6 sessions, so no tracked state, no case for the blind review and
  nothing to compare.** The protocol's stop rule (extraction valid in under 5% of real sessions) is met, and on
  Enrique's instruction the pilot was stopped at 18:45.
- **Why.** 14 of the 21 are D's grounding checks: the model's answer held venues, days and times, or events, that
  the message does not contain (unsupported inventory triple 7, unsupported event 4), or did not copy the words
  (nonliteral 2, unsafe extension 1). D's state is one inventory of events (venue, day, time) and one detail about
  one of them; ordinary personal memories rarely have that shape, and asked for it the model fills it in. 5 more
  are the model's own format errors (schema). The last 2 are timeouts, both in the first run with the protocol's
  2-second limit, while the model was loading; none since the limit went to 30 s.
- **How sure.** With no success in n tries the 95% upper bound is about 3/n: 14% per write and 50% per session
  here, so one afternoon does not establish the 5% threshold statistically. The stop rests on the reasons above,
  which point to the shape of the state rather than to chance. A stronger model would likely remove most format
  errors; that it would pass the grounding checks on messages without the shape is not expected, but it was not
  tested (inference, not measured). With the same adapter, llama3.1:8b gave a valid extraction for 3 of 6 synthetic
  messages that have the S1.16 shape (smoke test in the pilot doc).
- **Safety in the pilot.** Tap p95 at most 0.194 ms (G4: at most 2 ms). The saved aggregates hold counts and
  timings only and the ledger holds time and tokens per call; no case was saved; every model call went to loopback.
  Answers and stored rows were not compared live; the first delivery's tests G0–G3 cover them.
- **Cost.** 21 local calls, 5,054 tokens, no money. The shadow's work per write took 1.6 s (p50) and 4.9 to 5.6 s
  (p95), in the background.
- **What it changes.** As the protocol says: stop this line and report. The next step would be an extraction that
  discovers what a message is about instead of expecting S1.16's shape; that is outside this task and needs its own
  protocol, the current memory as baseline and data not used to tune it. No visible beta is recommended (0 tracked
  states of the 30 required); the flag stays off.
- **Stopped, and what is left.** The pilot folder's `.mcp.json` was renamed `.mcp.json.parado` and the last pilot
  server stopped. On Enrique's PC remain the test memory, the aggregates and the ledger in
  `~/.infinito/mam_beta1_pilot/data`, and the pinned checkout in `~/.infinito/mam_beta1_pilot/code`, until Enrique
  decides to delete them.

## Blocked, and what unblocks it

1. An answer-level comparison of the current memory (a model reading its packet) and any improvement claim: an
   authorized provider, and held-out data D was not developed on.
2. Any decision on real data: an authorized provider. Without one, the shadow records abstentions only; that is a
   valid pilot result for volumes, sessions and overhead.
3. The pilot: run and stopped on 2026-12-19 by the extraction rule (section above). Another pilot of S1.16-D on
   real writes would meet the same shape; a new extraction is a new line with its own protocol.
4. Known limits inherited from D, not changed here: one inventory and one detail per tracked state, a narrow
   bilingual grammar, overlapping names (S1.17), synthetic-only evidence.
