# DEV-PROV-14: durable attribution of quoted words

Question: can an account reopen no more than two exact excerpts in a fresh
process and distinguish the speaker from the stated origin of their words?
The main memory ID remains the same. Fixture producer knows the speaker from
the turn and marks speech as direct or quoted. Reported origin is deliberately
not verified authorship. This tests persistence and re-opening, not extraction
from audio or a verified original model response.

Frozen synthetic cases:
1. user says another assistant answered, then reads it aloud; user = speaker,
   other assistant = reported only, two original excerpts.
2. direct user statement; user = speaker and direct source, one excerpt.
3. quotes with no origin; speaker known, origin unknown, one excerpt.
4. portal correction of introduction; quote still opens but origin unknown.
5. original introduction forgotten, encrypted backup restored into another
   folder; quote opens, origin remains unknown. Compare a complete copy.
6. quote body corrected; old quote is not current evidence, no quotations.
7. other synthetic account; no speaker/origin/quotations.

Compare presence of structured attribution in ordinary active get_memory
against an evidence projection from the same authorized sealed SQLite image.
Use true subprocess reads, not in-process dictionaries. Only attach ID and
hash links (no duplicated full source text). Enforce 45 words max per excerpt,
require every source available and matching for the relevant claim; a lost
introduction should not remove independently supported speaker metadata.
This is isolated DEV code inside tests, no product API or main-source changes.
If it passes, next bridge is an authenticated capture event that produces
the bindings without trusting user-visible free-text labels, and a real MCP
getter over the stored binding. No production or held-out CONFIRM.
