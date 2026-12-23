# DEV AMS: retrieve captured chat by source and date, not corpus-wide recall
The current Personal MCP list pages the response, not the database read: its scan materializes the active store before checking text, project and budget. Device chat ingestion assigns the configured project label, which can be absent, rather than automatically using “WhatsApp”. Smaller pages therefore do not bound database work; querying project WhatsApp can also miss unlabelled observations. See pinned existing implementations: memory_access.py and remote_device_api.py. No causal inference about observed hosted timeouts.

| Unrelated records | Active rows materialized, page size 1 / 50 | SQL candidates materialized | Exact WhatsApp results | Local full → scoped median | Encrypted image open, separately |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 614 / 614 | 12 | 6 | 3.38 → 0.17 ms | 0.30 ms |
| 4,500 | 4,514 / 4,514 | 12 | 6 | 26.40 → 1.17 ms | 2.54 ms |
| 12,000 | 12,014 / 12,014 | 12 | 6 | 82.48 → 2.99 ms | 7.03 ms |

Actual SQLite store layout, local ephemeral database. The expression query still scans metadata in SQLite; it avoids deserializing unrelated full records, not all storage reads. No saved index or plaintext index is added. Exact postfilter checks timezone/day, provenance fields and channel header; inactive rows, other apps, body lookalikes, unknown timestamps and the upper boundary stay out. Added near-midnight microsecond cases after the preliminary run: strict SQL did not lose the upper insider on this build; padded SQL and exact Python validator both matched all six. Timings are local five-run medians after the connection is open (only the last column includes decrypt/open of full image). Cross-owner fixture is a separate connection, not proof of deployed ACL behavior.

Payload may contain only counts, a preview, a fragment or one direction. Six records are not six complete conversations, and this work neither restores missing message text nor confirms a real plan. The recorded date denotes episode end; this first control does not locate a given message inside an episode crossing midnight. No production query, no product patch, and no existing data changed.

Verify: `sha256sum -c frozen.sha256`, then with INFINITO importable, `python experiment.py`. Counts and eligible IDs are protected; millisecond readings vary by machine.
