# DEV #377: choose exact rows without IDs in the query

32 handwritten natural-language queries over the same five tables of
[BOE-A-2026-26129](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-26129);
20 have a unique answer and 12 require no single citation. Same one-row
evidence budget of 680 bytes. The exact answers and abstentions were unchanged
across three insertion orders; XML loaded on the parent's digest pin.

| Selector | Exact answer or justified abstention | Wrong cited row | Missed valid row |
|---|---:|---:|---:|
| SQLite FTS5 lexical | 15/32 | 16 | 1 |
| Unique municipality | 25/32 | 6 | 1 |
| Municipality/province and operation checks | 31/32 | 0 | 1 |

The typed selector returned 19/20 valid rows and all 12 intended abstentions:
it did not return one municipality for an entire province or a removal for
an addition. It still missed the implicit reference “la capital malagueña”,
so it does not pass the full-coverage condition. This is a fixed fixture for
one notice and a literal gazetteer, not an evaluation of general geographic
resolution. No aliases, real S6 ranker or generated answers tested; FTS5 is
a lexical control, not the production hybrid. Do not equate no citation with
no official record. Run `sha256sum -c frozen.sha256 && python find.py` here,
after fetching the pinned parent XML if necessary.
