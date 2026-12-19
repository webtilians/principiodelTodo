# MAM-BETA-1 | First delivery: isolated D, shadow off by default, parity and safety

**S1.16-D now runs in shadow beside the memory, off by default, with zero visible effect in tests and a tap that
costs 0.035 ms (p95).** The transcription takes the same decisions as #388 on every synthetic case built from #388's
own sources (P1), and with it the unchanged #388 audit rebuilds all 14 archived panels exactly, three passes,
every arm, including D's published 3,647/3,846 and 78/78 direct (P2). The offline comparison and the pilot are not
run yet: the pilot needs Enrique's yes and, for any decision, an authorized provider. No result here is an
improvement claim. Nothing was switched on or deployed.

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

## Offline comparison: built, not run

`observatory/mam_beta1_compare.py` writes every message of each synthetic conversation through the current memory
and scores W and R per turn against D's archived decisions, plus a latest-wins proxy for an answer-level view and a
blind review packet. It was exercised end to end on a stub archive to check the mechanics; those numbers mean
nothing and are not reported. The trial16 archives it reads are the ones downloaded for P2; the run on them is
the next step.

## Blocked, and what unblocks it

1. The offline comparison: not blocked any more (artifacts downloaded and verified); not run yet.
2. Any decision on real data: an authorized provider. Without one, the shadow records abstentions only; that is a
   valid pilot result for volumes, sessions and overhead.
3. The pilot itself and the blind review: Enrique's yes, then at least a week of use (procedure in the pilot doc).
4. Known limits inherited from D, not changed here: one inventory and one detail per tracked state, a narrow
   bilingual grammar, overlapping names (S1.17), synthetic-only evidence.
