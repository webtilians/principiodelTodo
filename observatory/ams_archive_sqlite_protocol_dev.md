# AMS DEV physical SQLite storage check

Does storing lossless body blocks still fit all records at 60/80% when charging
the actual pages used by the local SQLite store, including the normalized text,
indices and Hash128 JSON embeddings? Keep the current schema and ranking inputs.
Use three public-derived DEV banks from the lossless write test; use four frozen
arrival seeds (13, 22, 38, 41), at one and sixteen repeats with unique fixture IDs.
Copies are size stress cases, not independent retrieval evidence. Compare all
raw records to a shadow database with a body pointer in each row and blocks of
four in a SQLite table. Verify bodies, sources, embeddings and per-question
top-four IDs after complete rehydration. For the one-repeat banks additionally
compare actual raw recent-fit at the same physical cap: take the newest
contiguous suffix that fits (compacted database rebuilt per prefix size, offline).
Charge SQLite page size × page count after VACUUM and close; shadow block table
included. No WAL, backups, logs, service configuration, cloud/real data,
latency, storage API or direct ranking on pointer rows. Compression in the prior
archive-only experiment is not a prediction of these physical budgets.
