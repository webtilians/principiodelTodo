# DEV2: continuity at read time, not reference rewriting at ingestion

Use the pinned Maspalomas source clauses and synthetic dialogue turns (no personal
messages). Each query is given its field and cutoff. Compare query only,
inherit latest mentioned scope, and inherit only with an immediate requester
assertion in the same dossier/thread, visible at the cutoff, and an explicit
linguistic continuation cue. Explicit present scope takes precedence; an ambiguous
two-scope reference does not silently inherit. Dossier/thread/source-role metadata
are fixture inputs, not inferred. No write-back and no overlap with MAM-S1 write-time work.

Score exact answer plus source IDs, correct clarifications and use of unsupported
inherited scope. Cases include dossier/thread switches, inserted turns, quoting a
third party, future turns and a cue that is conversational but not a reference.
Use both corpus orders, same available clauses and a two-source cap; inspect
negative cases separately. Proceed only if guarded transfer adds valid grounded
resolutions without an unsupported choice and has nonzero coverage of two distinct
continuation cue types. This is a developmental feasibility test even if it passes.
Do not retune on this bank after first execution.
