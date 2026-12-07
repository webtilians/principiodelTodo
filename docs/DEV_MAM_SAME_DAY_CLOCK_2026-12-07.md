# DEV-MAM: intraday evidence through authenticated MCP

Question: can an assistant distinguish the operative statement from a same-day,
late-saved correction without changing retrieval, and what remains unknowable?
No model, paid provider, CONFIRM partition, real account or production.

Use the real local signed-in OAuth MCP remember, recall and get_memory. Each
fixture has exactly two independent same-project decision records with distinct
text, written in the fixed order A then B. Both are authoritative by construction
and concern exactly the same scope. They are statements with known effective
time; the supplied timestamp plays that role only in this test. Never infer
authority, scope, validity or ingestion time from arbitrary supplied dates.

Freeze before running:
- A 09:00Z, B 17:00Z, current => B; reversed clocks => A.
- Same two histories as of 12:00Z => A and B respectively.
- A 12:30+02:00, B 11:00Z, current => B, and as of 10:45Z => A.
- A 23:40-02:00, B next day 00:30Z, current => A.
- A 09:00Z, B 17:00Z, as of 08:00Z => no evidence yet.
- Both the same day with no time, intraday query => abstain.
- Two distinct date-only dates, current => B (control).
- A and B the very same known instant written with distinct offsets => abstain.

Compare stock chronological positional reading with a same-budget projection of
exact recorded timestamps, retaining the same selected two IDs, order and
original words, no added request, limit 2, max_chars 1000, two verbatim short
citations. A single fixed deterministic reader uses offset-aware comparisons
when possible; with only distinct dates it uses day order for a current query.
With stock same-day current records it chooses the final position, and with an
intraday query lacking precise times it abstains. Also measure a cautious stock
policy that abstains instead of choosing a position on same-day current ties.
The projection preserves date-only/naive data at day precision; same-instant
conflict requires abstention, and zero applicable timed records is different
from an unknown order. Neither policy assumes future/unknown time is applicable.
Use actual get_memory to test whether a second read recovers finer clock data.
Verify exact evidence remains unchanged and another account cannot read it.

Gate: all predeclared current/as-of/abstention answers correct in candidate,
zero losses on controls, no new citation, no extra retrieval call, no access
expansion. Count missed and false certainties and returned characters. A pass
justifies validating the contract with explicit effective/received clocks and
real provenance on new cases, not deploying, ranking superiority, changing
the date field, or granting execution authority. A failure identifies what the
projection misses; do not silently tune this set.
