# DEV: device-note capture is not authorship — 2026-12-06

## Protocol (before running)

Question: what can a newly authorized memory client prove about a text note sent
by an authenticated device, if the native note sender does not encode whether
the text was dictated, typed or shared? Control: master at
`1c8d7e479c16b32816b8e6997b18e3e6d0b8f2e3`. Candidate: change only the
capture/source wording; retain device identity, note type, sealed write, IDs,
deduplication and permissions. Do not infer input mode from note content.

Use the real local Device API v1 and its OAuth fixture, then a different OAuth
MCP client making one recall plus one exact read per note in each arm. The two
synthetic notes below exercise the same Swift wire shape (only text in payload).
Test both locales using the same signed-in synthetic device and account. The
texts do not identify their underlying capture route:

| Captured text | Test premise (not in payload) | Correct attribution |
| --- | --- | --- |
| La maqueta de olivo llevará un círculo ámbar | dictated by the account owner | device sent it; original author not verified |
| La maqueta de esparto llevará un triángulo malva | words from another assistant, shared by the owner | same; cannot say owner wrote it |

Gate: both texts unchanged in recall and exact read, device source retained
without either human-authorship assertion; same encrypted store contains both
with `origin=declared`. Existing note idempotency, privacy and authorization
tests must remain green. If the neutral label still implies authorship at either
read, do not recommend it. This is not a ranking comparison, an iPhone runtime
test, a claim of independent authorship, or a repair to old records. A future
device experiment adds explicit capture metadata and tests the actual shortcuts
in TestFlight. No production, live accounts or sealed evaluation data.
