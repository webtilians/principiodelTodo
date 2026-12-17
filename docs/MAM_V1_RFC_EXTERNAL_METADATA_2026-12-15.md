# MAM DEV2-R: external RFC Editor index validation

## Frozen evaluation protocol

Source: the public RFC Editor machine-readable index, read locally from
https://www.rfc-editor.org/rfc/rfc-index.xml. Use only document IDs,
publication month/year, and the forward `Obsoletes` field. The independent
source supplies genuine links, not independently annotated conversation
cases. No RFC body, proprietary or user data. No model or training.

Select up to 16 distinct source RFCs in each of two strata (one direct
successor, multiple direct successors), published in 2000–2025 with all
their indexed direct successors dated within that range and strictly after
the source month. Order within strata by SHA-256 of "MAM-RFC-2026:" plus
source ID. Use two cutoffs per source: immediately before the first successor
month, and the end of the last successor month. Dates in the adapter use the
first day of the publication month solely for comparison; they are not actual
publication times. The expected output is the source RFC, the sole successor,
or no unique successor. Multiple obsoleting documents can coexist; this is a
multi-successor ambiguity proxy, not a normative contradiction.

Transform the external triples to the existing strict R research grammar and
stable UUIDs. Include the first two unrelated RFCs from the same month as
scope distractors (if available). Both compared modes see the same SQLite
snapshot and grants: original guarded link expansion versus the opt-in audit
for full evidence pairs; fixed initial three, at most one second lookup and
two cited sources. Measure each per stratum, distinguish older state,
unique replacement and abstention, check no out-of-scope/future selection,
and count ranking calls. Pass for this external check requires all
multi-successor abstentions and no deterioration on single or historical
cases, no inadmissible selection or false certification. Don't retune the
selector if it fails. This is not CONFIRM or a test of extraction from natural
language, unrelated domains or production behavior.

Reproduce with:
```sh
PYTHONPATH=src:. python -m observatory.mam_dev2_rfc_external /path/to/rfc-index.xml
```

## Observed result

Source snapshot SHA-256:
`d0c01385e6e05c19a412b4540e478347b523ddb8461aedc593d2253d5b090ab5`.
In the eligible range there were 559 single and 29 multiple-source histories.
The fixed selection sampled 16 of each, evaluated at two dates per history.

| External cases | Previous guarded mode | Full-pair audit |
|---|---:|---:|
| Before first replacement | 32/32 | 32/32 |
| After a unique replacement | 16/16 | 16/16 |
| After multiple replacements; no unique successor | 16/16 | 16/16 |
| Inadmissible or future evidence selected | 0 | 0 |
| Ranking calls | 128 | 128 |

Both modes passed the stated external test. There was no incremental gain:
the earlier mode already reached its bounded follow-up in all these snapshots.
This is evidence that the audited variant preserves behavior on external
metadata, not that it beats the earlier variant on external conflicts. A
different external corpus with misleading lexical retrieval and real
contradictory claims is still needed. The evaluation uses month-resolution
metadata; several old RFCs may share successors, so these rows are not
statistically independent. See RFC 7230's [official record](https://www.rfc-editor.org/info/rfc7230/)
for an example of multiple obsoleting documents that are not contradictory.
