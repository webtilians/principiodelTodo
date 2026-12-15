# DEV2-R: external Spanish language coverage check

Protocol: freeze #328 at 51d9828 and read only the Spanish validation split
of [XNLI 1.0](https://github.com/facebookresearch/XNLI) (Conneau et al.,
2018, [paper](https://aclanthology.org/D18-1269/)). Do not tune on any
rows, use XNLI test, or touch INFINITO CONFIRM. Measure how often each raw
sentence is within the pattern language and how many pairs can produce a
result if supplied verified test context. No normalization beyond that of
the frozen implementation, and no reconstruction of factual provenance.
For eligible pairs replay the actual SQLite detector with a shared artificial
occurrence and time, marking this assumption separately. The comparison with a
naive leading “no” trigger is a sanity baseline, not a rival semantic system.
Report abstentions and false alerts separately; zero alerts is not accuracy.
Report only counts, URL, checksum and code, not any source sentences.

## Observed

Archive SHA-256 `4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1`.
Run with `PYTHONPATH=src:. python -m observatory.mam_es_xnli_scope XNLI-1.0.zip`.

| Spanish validation labels | Pairs | Bounded alerts | No eligible pair | Leading “no” alerts |
|---|---:|---:|---:|---:|
| Contradiction | 830 | 0 | 830 | 118 |
| Entailment | 830 | 0 | 830 | 54 |
| Neutral | 830 | 0 | 830 | 45 |

There were zero matched input sentences and hence zero SQLite calls in this
diagnostic. The earlier 211 repository tests still pass. The result establishes
no general-language coverage on this sample, not that there are zero actual
contradictions or that persistence is broken. XNLI is translated and not a
memory timeline: it cannot validate authority, effective dates or receipt
dates. The naive word trigger flags 99 pairs that are not labelled as
contradictory; do not promote it. Keep the existing rules as high-specificity
witnesses for their narrow domain; do not extend them as a general detector
from these examples. An independent development set of real Spanish task
updates and a separate candidate generator are needed to measure progress
without weakening source and time guards.
