# MAM-BETA-1 | First delivery: isolated D, shadow off by default, parity and safety

**S1.16-D now runs in shadow beside the memory, off by default, with zero visible effect in tests and a tap that
costs 0.035 ms (p95).** The transcription takes the same decisions as #388 on every synthetic case built from #388's
own sources (P1). The archive parity (P2), the offline comparison and the pilot are not run yet: P2 and the
comparison need the #388 Actions artifacts, and the pilot needs Enrique's yes and, for any decision, an authorized
provider. No result here is an improvement claim. Nothing was switched on or deployed.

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

**P2, archive: not run.** It needs the 28 artifacts listed in the manifest (about 0.64 MB zipped, synthetic) from
Actions runs 50333735928, 50170543323 and 50170902371. `python -m observatory.mam_beta1_parity p2 --artifacts DIR`
runs the unchanged #388 audit with D replaced by the transcription; it asserts that all 14 archives, 3 passes each
(1,282 keys per pass, 3,647/3,846 for D, 78/78 direct), are rebuilt exactly.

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
nothing and are not reported. The real run needs the trial16 archives (same artifacts as P2).

## Blocked, and what unblocks it

1. P2 and the offline comparison: download of the artifacts above (synthetic, from this repository's Actions).
2. Any decision on real data: an authorized provider. Without one, the shadow records abstentions only; that is a
   valid pilot result for volumes, sessions and overhead.
3. The pilot itself and the blind review: Enrique's yes, then at least a week of use (procedure in the pilot doc).
4. Known limits inherited from D, not changed here: one inventory and one detail per tracked state, a narrow
   bilingual grammar, overlapping names (S1.17), synthetic-only evidence.
