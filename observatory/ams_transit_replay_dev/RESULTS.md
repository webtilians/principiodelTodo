# AMS DEV: transit replay and independent evidence
Run: `node observatory/ams_transit_replay_dev/audit.mjs`, compares with result.json. The JS was also executed in an isolated V8 runtime. Each metric counts two replay orders of four templated lines in each family: 48 evaluations per cap, not 48 independent datasets. All per-order selected IDs and bytes matched. Report arrays are [useful groups, complete queries, discarded deliveries, useful groups lost from the candidate pool].

| Cap per query | Hybrid | Exact body | Authenticated key | Save-all (896 B) |
| --- | --- | --- | --- | --- |
| 448 B | 72/128; 0/48 | 96/128; 16/48 | 88/128; 8/48 | 128/128; 48/48 |
| 672 B | 120/128; 40/48 | 104/128; 24/48 | 128/128; 48/48 | 128/128; 48/48 |

The keyed arm never reduced a useful evidence group out of the candidate pool and had no family-level regression against hybrid. At 448 B, text collapse kept more total groups, but suppressed 24 useful candidate groups (8 distinct revision, 8 independent operator, 8 other stream in replay exposures); no text-only promotion. Authenticated dedup retained all three on the revision family at 672 B; hybrid retained 16/24 there. With missing provenance neither safe keyed selection nor hybrid found the older alternative at 448 B (8/16). This is a deployment blocker for default use on incomplete imports, not permission to guess provenance. This experiment models read-time candidate selection, with no data loss, no true semantic retrieval or baseline production measurement, no real webhook payload, and no implication for live writes or bytes saved on disk. A separate empirical validation would be needed for stable event/revision identities.
