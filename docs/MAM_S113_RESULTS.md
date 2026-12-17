# MAM-S1.13 | Generalization and repeatability

**Gate failed.** Do not promote. The reader was unchanged from #382. The preflight replay of stored S1.12 answers was 982/982. Fresh calls lost the same nine historical keys on all three passes.

[Protocol](https://github.com/webtilians/principiodelTodo/commit/507a57f39c9429ebdc70120b00e1129201574462) · [Manifest and code](https://github.com/webtilians/principiodelTodo/tree/1def1a548fc215ec548dec7bd941f06a84a93392) · [42 tests and preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50170543323) · [Live](https://github.com/webtilians/principiodelTodo/actions/runs/50170902371) · [Offline audit](https://github.com/webtilians/principiodelTodo/actions/runs/50171876272)

The offline audit verified all 39 archive hashes, request digests, reconstructed results and 3,342 scored states. Live scoring failures were retained. No rerolls or majority vote.

| Pass | Historical /982 | Single /60 | Dual /72 | New /132 | All /1114 | Calls | Tokens | Longest panel (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 973 | 38 | 51 | 89 | 1062 | 1025 | 347743 | 92.542 |
| 2 | 973 | 38 | 50 | 88 | 1061 | 1026 | 348224 | 90.206 |
| 3 | 973 | 41 | 53 | 94 | 1067 | 1025 | 347746 | 86.849 |

## Stability by aligned key

| Panel | Always correct | Always incorrect | Mixed | Effective result changed | Raw decision text changed |
|---|---:|---:|---:|---:|---:|
| Historical | 973 | 9 | 0 | 0 | 6 |
| Single | 38 | 19 | 3 | 8 | 8 |
| Dual | 48 | 19 | 5 | 9 | 9 |
| Total | 1059 | 47 | 8 | 17 | 23 |

Of the 132 new keys, 115 had identical effective results. Only 86 were consistently right. Nine varied without ever becoming correct. Effective states distinguish event, pending, invalid and unavailable. Raw extraction text varied for 16 of 108 tracks. The 551 decision bypasses include legitimate abstentions. Fresh calls shared no responses across passes, but identical temperature-zero requests to one service do not establish statistical independence.

## New material

New state accuracy was 271/396 (68.43%). Spanish 136/198, English 135/198. Zero of twelve complete histories passed in any run. Dual scenarios used two separately initialized tracks receiving identical follow-ups. A complete dual history requires both tracks. Tags refer to the turn, so upstream errors can propagate.

| Primary tag | Single | Dual |
|---|---:|---:|
| Opening | 22/24 | 24/24 |
| Ambiguous | 19/21 | 6/6 |
| Clue | 16/18 | — |
| Pronoun | 0/24 | 5/24 |
| Aside | 15/27 | 31/42 |
| Compound | 0/21 | — |
| Dispute | 27/27 | — |
| Fragment | 18/18 | 9/12 |
| Paired assignment | — | 17/24 |
| Overlapping conflicts | — | 30/36 |
| Partial resolution | — | 32/48 |

New simulated withdrawal misses by pass were 36, 35, 37. Collateral losses were 5, 7, 3. Invalid action/extraction counts were 7, 6, 3. No real memory was modified.

## Failure analysis

1. Historical dialogue 9 returned an empty detail instead of “One match is televised” on all three fresh passes. The literal guard rejected it, invalidating all nine states each time. This is one repeated extraction failure. The arbitration logic never got to decide those turns.
2. On mercado the model returned “también está pagado” twice before extracting “Una compra incluye reparto” on pass three.
3. In the third pass all seven single compound turns reached the candidate reader. Five exposed only the shorter prefix, including La Plaza for La Plaza Nueva and South Bank for South Bank East. Fox and Hound and Oak and Ivy exposed no candidate. The conjunction split and competing substring match should be tested independently.
4. Of 24 single pronoun outcomes, 17 bypassed inference, two had unavailable extraction and five reached the model. A reader requiring a literal event in the current message cannot resolve an unambiguous antecedent on its own.

## Next controlled comparison

Keep all 1,114 keys. Test source-grounded extraction validation, longest unambiguous entity matching before clause splitting, and an antecedent candidate carrying the earlier source turn. Use minimal pairs with ambiguous alternatives where abstention is correct. Isolate each intervention and recheck all three passes before considering a shadow beta. These synthetic histories cannot estimate production or Lite performance.
