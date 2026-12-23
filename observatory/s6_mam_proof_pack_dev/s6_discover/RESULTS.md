# DEV #377: citation discovery without offsets

| Selector | Exact or correct abstention | Unsafe citations | Missed positive cases |
|---|---:|---:|---:|
| First lexical match | 12/30 | 18 | 0 |
| Last lexical match | 21/30 | 9 | 0 |
| Section, quotation and polarity checks | 27/30 | 0 | 3 |

The conservative arm retrieved 15 of 18 valid citations and withheld all 12
inadmissible single-sentence citations. Its three misses were real decisions
written under a nonstandard heading. It failed the predeclared full-coverage
gate. Keep it as a restricted monitor or candidate generator, not a general
selector. Expanding one heading on this bank would not be a transfer test.
Try independently sourced Spanish documents before widening grammar and keep a
route for commitments split across spans instead of stitching them silently.

Each reported citation is the exact original UTF-8 byte interval with its
SHA-256, with at most one citation and 180 evidence bytes. No trusted pointer
was passed to the selector and reversed case order gave identical outputs.
Fixture authors defined a separate exact gold span and known site/task. This is diagnostic only:
no retrieval ranking, token packing, issuer authenticity, real chats,
S6 protected data, or model outcomes. Run `sha256sum -c frozen.sha256` and
`python replay.py` here to reproduce.
