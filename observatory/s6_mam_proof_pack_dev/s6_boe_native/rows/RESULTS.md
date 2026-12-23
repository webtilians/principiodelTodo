# DEV #377: cite the requested row, not the whole table

On the five replacement/renumbering tables of
[BOE-A-2026-26129](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-26129),
a 680-byte cap held full operative paragraph plus table for 8/33 individual
row requests. The exact requested row, four headers and operative paragraph
fit in 33/33 (241–393 UTF-8 bytes for the text envelope). The three tables
that did not fit contained the other 25 rows. Both arms still furnished only
2/5 whole-table requests and refused all five existing IDs queried under the
wrong scope. The row arm does not return a partial result as a full table.

Queries supply the exact official row ID and table scope; this tests evidence
representation after identification, not retrieval from free-form wording.
All five tables belong to one notice. The branch does not validate statutory
effect, alter production, make LLM claims or modify the protected S6 bank.
Reproduce with parent XML fetch/hash pin, then run `sha256sum -c frozen.sha256`
and `python replay.py` in this directory. The trace stores identifiers,
locators and hashes, not the full original documents.
