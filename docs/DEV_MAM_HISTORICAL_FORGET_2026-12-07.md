# DEV-MAM: historical evidence must not revive deleted memories

Question: through authenticated local MCP, can the same two selected
sources answer what applied and what the system knew at 10:00, without
reviving a source deleted through the real portal? DEV only, no production,
real accounts, models, CONFIRM, dependency changes or new product API.

Freeze synthetic fixtures: fictional reception Olivo, 2026-07-14 UTC;
A lateral is effective 08:00, received 07:30. B varies:

| Case | B effective / received | Kind | Applied at 10:00 | Known and applicable at 10:00 |
|---|---|---|---|---|
| late | 09:00 / 13:15 | decision B main | B | A |
| future | 14:00 / 09:00 | decision B main | A | A |
| proposed | 09:00 / 09:00 | proposal B main | A | A |
| withdrawal | 09:00 / 09:00 | decision B withdraws A | withdrawn | withdrawn |
| forget before portal action | 14:00 / 09:00 | decision B main | A | A |
| forget after portal action | same records with A deleted | decision B main | abstain | abstain |

For each case use fresh synthetic account, actual local signed-in OAuth MCP
remember and recall, sealed SQLite and two less relevant same-project notes
(flower pots in the garden and monthly stationery cost). Both A and B have
the exact same topical anchors "acceso viajeros recepción Olivo". Use those
anchors literally for retrieval, same query and limit 2 in all arms, and keep
stock selection, order, original excerpts and number of calls. Verify the
actual SQLite search path is taken and log limit and over-retrieval. No remote
reranker. These are isolated scope/authority fixtures: client-supplied kind,
text and date represent labeled effective date and decision authority ONLY in
the fixture. They do not authenticate a manager. The server-side record
constructor receives a test clock controlling created_at; assert the stored
value through readback in the projection. created_at is not proven durable
commit order.

Compare stock positional reading (last topical record), a test-only projection
with only effective time, another with only observed time, and two clocks.
The deterministic projected reader excludes proposals and unrelated notes;
effective filters effective time against 10:00; observed-only substitutes
observation for effective time; dual filters by effective time, plus observation
only for the knowledge question, then selects the most recent applicable
transition by effective time. In all fixtures the withdrawal is expressly scoped
to A. Use an extra stale-reader ablation only after deletion: show that a
frozen pre-deletion candidate list would emit the deleted answer. Never send
stale data in the proposed projection. Bound the evidence to two short
citations, 45 words each, 1000 characters per recall in these fixtures (measured,
not a new MCP parameter), one recall per arm. Log false certainties,
misses, gains, losses and bytes/chars. Exact-ID and portal calls are probes,
not part of any answer reader's budget.

Via real MCP memory_page, sign into the portal and submit POST delete for A;
verify successful delete and a fresh OAuth reader's recall, exact-ID, and
memory_page link generation for A, and check B still opens. Confirm genuinely
superseded-but-retained A remains available and still answers the earlier
knowledge question; another account cannot open exact evidence. This tests
the active paths, not irreversible physical deletion, cached clients in
production, independent paraphrases or restoration from an older backup.

Gate: all 12 frozen candidate outcomes, no false certainty/loss, no forgotten
text/ID shown by active recall or exact record; don't reopen it via memory_page.
If SQLite omits A/B or a path exposes A after deletion, record as a failure,
not a ranker or threshold adjustment on this set. A pass justifies a new test
with a genuine server confirmation actor and more competing candidates, not
integration or claims on language models, benchmarks or the market.
