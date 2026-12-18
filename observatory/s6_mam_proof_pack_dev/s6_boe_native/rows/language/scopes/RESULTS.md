# DEV #377: province, edition and office must agree

Replayed the *exact Python* at 3fe966bb, not the earlier JS diagnostic.
Both arms returned at most one row at the original 680 UTF-8 byte limit.
Results were invariant when candidate order was reversed.

| Bank | Exact previous selector | Scope checks | Wrong citations before → after |
|---|---:|---:|---:|
| Eight paired provinces, 2026 notice | 9/16 | 16/16 | 7 → 0 |
| Transfer across both notices | 9/20 | 20/20 | 0 → 0 |
| Frozen original queries | 31/32 | 31/32 | 0 → 0 |

For example, Torrevieja/Alicante and Torrevieja/Sevilla previously selected
the same Alicante row despite the explicit contradiction. Both are now
handled separately. Benacazón is present in two contest editions at different
roles and IDs, and Andorra/Teruel has two additions in the older edition:
without enough evidence, no single row is cited. The older source is a joint
2024–2025 edition published in 2025, not two publication dates. The missed
“capital malagueña” still does not resolve in the frozen bank.

Sources: [2026 correction](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-26129)
and the two addition tables of the [2025 correction](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-22466).
Parenthesized province names and explicit edition/office terms were the tested
forms; no claim about arbitrary phrasing, temporal precedence, exhaustive
coverage of 2025, or live S6. The 20-case test was designed around known
collisions and is not a blind benchmark.

Fetch the parent XML and the older source with
`sh fetch_older.sh`; then `sha256sum -c frozen.sha256 && python replay.py`.
Both XML pins are checked; output contains row and source locators, not
republished original text. No production change.
