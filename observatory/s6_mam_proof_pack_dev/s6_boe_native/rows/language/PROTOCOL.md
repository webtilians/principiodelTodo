# DEV: select one BOE row from Spanish queries without its ID

32 handwritten queries (with gold row or correct abstention), public XML and
exact packing contract from the parent test. No row ID or explicit block index
in query. Compare lexical SQLite FTS5, municipality-only unique matching, and
typed municipality/province plus addition/removal/renumbering and broad/unknown
intent checks. Parse municipality/province and section role from existing XML
columns and operative paragraph, not gold. In scope checking, use the same
deterministic longest token-bounded gazetteer match across rows. Budget 680
UTF-8 bytes for one row+header/operation or no citation. Score exact row,
wrong citation, missed valid row, correct abstention. Compare three candidate
load orders. Contention: same name in different columns, queries with more
than one valid row, incompatible operation, or implicit wording. Require zero
wrong citations and 100% of positives for promotion. This one-document DEV
does not prove general Spanish QA, official status or production performance.
