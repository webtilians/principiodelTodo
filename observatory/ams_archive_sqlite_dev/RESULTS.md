# DEV physical SQLite: pooled blocks pass, isolated banks do not shrink
Frozen protocol plus Python harness in this directory. From this directory in a checkout with the project installed, run `sha256sum -c frozen.sha256`, then `python experiment.py | cmp result.json -`. Executed twice locally with byte-identical JSON. All 360 records per cohort, and all 12 per isolated DB, read back byte-exact via exact ID. Unknown returned no record, corrupt test blob failed closed, no checksum or user data rewritten. Each group decodes at most two other records. The stress cohort is paired, not independent validation.

| Cohort | SQLite layout | File after checkpoint | Main + WAL before checkpoint | Total across 30 tiny DBs |
| --- | --- | ---: | ---: | ---: |
| Radio | Raw | 139,264 | 144,208 | 368,640 |
| Radio | One compressed row | 110,592 | 115,368 | 368,640 |
| Radio | Up to three compressed rows | 65,536 | 70,048 | 368,640 |
| Opaque stress | Raw | 266,240 | 271,928 | 614,400 |
| Opaque stress | One compressed row | 233,472 | 238,968 | 614,400 |
| Opaque stress | Up to three compressed rows | 184,320 | 189,528 | 614,400 |

Block3 uses 47.1% and 69.2% of raw checkpointed pooled bytes, passing the 80% DEV gate and never growing an isolated input, but not shrinking a single isolated bank either. Pooled exact-ID map remains three pages in all arms. WAL is separate and truncated after the one bulk-load checkpoint. Not deployed. No test of incremental changes, delete/forget, encrypted files, ranking or retrieval quality, CPU, timing or production schema. This only supports a pooled lossless archive under this workload, not auto-discarding memories or a separate compressed SQLite file per small scope.
