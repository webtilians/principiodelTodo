# AMS DEV SQLite archive: adjust only the representation of ranking vectors

Rerun all 24 cases of the physical archive test with the same corpus, seeds,
scales, SQLite page measurement, rehydration and byte thresholds. Add two arms
that compress each stored embedding JSON byte-for-byte, alone or with body
blocks. The control is the original SQLite image and unchanged body-only
shadow. Charge all tables, pointers and indices after VACUUM; active state and
all original bytes must survive, and restored top-four ranking must match.
A candidate for investigation must fit 80% of original pages on all cases
and be exact. Record 60% separately. This does not benchmark ranking directly
from compressed columns, production embeddings, write latency, WAL or migration.
