# DEV #377: transfer to official Spanish correction notices

Eight official XML notices, 14 gold operative locations, same 680 excerpt-byte
limit and one bundle per relation. The XML was read from the BOE and pinned by
SHA-256; only locators, manifests and test outputs are stored here.

| Strategy | Exact bundles | Wrong bundles | Missing bundles | Wrong-side old-text extracts |
|---|---:|---:|---:|---:|
| Local marker | 5/14 | 3 | 9 | 0 |
| Neighbor-aware structure | 10/14 | 1 | 4 | 0 |

Three required table bundles in [BOE-A-2026-26129](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-26129)
cannot fit in 680 bytes when the instruction and complete replacement block
both have to be present. The fourth miss is different: in
[BOE-A-2025-20839](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-20839)
the rule sent the repeated heading rather than the replacement paragraph.
It therefore recovered 10/11 feasible relations and did not pass the
zero-wrong-citations gate. Both arms located both inline changes in
[BOE-A-2026-14877](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-14877)
without conflating them. Heading errors in the table
are not extra events: wrong citations and missed correct citations can
describe the same location. No proposal to add a heading regex based only on
this sample; a structural row with its columns, operation, scope and
original locator is the better next bounded test for the three oversized cases.

The sample was selected through search, so the counts do not estimate general
accuracy. The XML parser supplies normalized textual units rather than raw XML
byte offsets; the result hashes those exact normalized excerpts and records
body-child locators. This does not verify subsequent legal validity or how S6
would rank or answer. Replay: `sh fetch.sh && sha256sum -c frozen.sha256 &&
python replay.py`; any XML digest change fails rather than silently updating.
