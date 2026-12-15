# DEV2-R: natural Spanish contradictions and real corrections

## Protocol fixed before execution

Four short verbatim excerpts of published BOE corrections (dates, year,
and calendar-vs-working days), four constructed Spanish clashes between
apparently current statements, and four constructed negatives (question,
proposal, quoted statement without authority, different scope). Public
correction excerpts are real language, but document time and truth labels
are not supplied to the extractor as hints. Constructed pairs are not a
human-authored evaluation corpus. This is a diagnostic of the current
rules, not an assessment of H/J.

Run the unchanged strict extractor R and the existing DEV1b explicit-Spanish
fallback on the raw texts. Apply an isolated SQLite store, three initial
candidates, at most one directed lookup, two evidence sources, trusted
read grants, and no certified coverage. Do not rewrite natural input
into rule syntax in either arm. As a *separate positive control*, use
manually structured equivalents on the same broad cases to check whether
the resolver can distinguish a correction and incompatible claims once
given their exact structure. This control is not a score for language
recognition. No tuning on this set, model calls, user data or product changes.

Count correct visible correction and explicit conflict separately. An
insufficient answer on a positive counts as missed, not correct. Insufficient
on negatives is the safe outcome. If positives fail but structured controls
pass, route the next experiment to extraction instead of reworking ranking.
Public BOE sources: https://www.boe.es/buscar/doc.php?id=BOE-B-2025-16329,
https://www.boe.es/buscar/doc.php?id=BOE-B-2025-33214,
https://www.boe.es/buscar/doc.php?id=BOE-A-2025-9770,
and https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-994.
This is engineering test material, not current legal or deadline advice.

## Observed result

| Input | Strict R | R + explicit Spanish DEV1b | Structured diagnostic |
|---|---:|---:|---:|
| Public corrections in natural Spanish | 0/4 | 0/4 | 4/4 |
| Incompatible natural-language claims | 0/4 | 0/4 | 4/4 |
| Negatives not promoted | 4/4 | 4/4 | not applicable |

On every missed positive the engine gave insufficient evidence with no
citations; it did not identify a conflict. An explicit DEV1b grammar positive
passed, so the natural subset was actually wired in. The structured controls
did not use the literal input: they test resolution only. These observations
separate extraction failure from resolver behavior for these cases, not all
failures elsewhere. 133 focused tests passed, including 13 new diagnostics.
Next: a separate read-only candidate extractor for authentic old/new spans,
testing fresh paraphrases and near-negatives without letting a quote invent
authority, scope, revision target, or effective time.
