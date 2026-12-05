# DEV-PROV-09: When a reflection loses the memory it rests on

Question: can an old reflection still supply provisional advice through signed-in
MCP recall after a person corrects a cited memory in the actual portal?

Frozen synthetic DEV cases (no model, sealed seeds or live accounts):

| Case | Source change | Gold: eligible to append to recall |
|---|---|---|
| 1 | No change, both sources exist | Yes |
| 2 | Change only an uncited note, both sources exist | Yes |
| 3 | Change approval to reconciliation, one of two citations changes ID | No |
| 4 | Change approval to reconciliation, sole source changes ID | No |
| 5 | Forget the sole source through MCP | No |

Keep the query, source count by case, entry point and budgets unchanged across
arms. Control: actual encrypted signed-in recall and existing reflection
selection. Candidate: test-only preselection requiring every cited source ID
to be active, then unchanged scorer (so stale items don't consume selection
slots); gather active IDs via the stock authenticated listing in each small
fixture. Record whether the specific advice appears and whether corrected
evidence still appears. If stock returns stale advice, separately verify whether
the explicit history still contains it; historical access and automatic recall
are different contracts. Do not equate older opinions with factual authority or
claim that an active citation semantically entails a reflection.

Gate: zero stale advice, zero lost valid controls, preserve corrected facts.
If the active-ID check helps here, next test actual same-snapshot implementation
and the case where a valid reconfirmation has a new ID. This is not a product
implementation, latency claim, or proof about all corrections.
