# Two authorized corrections versus independent evidence (DEV #377)

24 synthetic Spanish queries, six layouts per size profile, 512 candidates per
query, exact counted 2,000-token cap including the prefix. Same pinned S5
packer and GPT-2 assets as the parent study. Fast and slow packers agreed
exactly in both canonicalized arrival orders. No unauthorized promotion.

| Order | First decision with proof | Second decision with proof | Access fact | All five IDs present | Cases losing baseline evidence |
|---|---:|---:|---:|---:|---:|
| Supplied order | 0/24 | 0/24 | 24/24 | 0/24 | 0 |
| Reserve first correction | 24/24 | 0/24 | 24/24 | 0/24 | 0 |
| Reserve both corrections | 24/24 | 24/24 | 12/24 | 12/24 | 12 |
| Admit known access fact before both corrections | 24/24 | 12/24 | 24/24 | 12/24 | 0 |

All 12 cases in the two smaller profiles could contain all five original
records. All 12 in the two larger profiles could not. The 12 gains in fully
answered cases therefore tie; unrestricted reservation fails the predeclared
zero-displacement gate. Prioritizing the known access fact passes this synthetic
gate but necessarily leaves the second correction out in the 12 infeasible
cases. It is an oracle placement, not a way to identify independent facts in
general. Do not claim that a shortened excerpt, a cited ID by itself, or a live
S6 response would retain original evidence. An independent next test would
verify each short evidence span against the original before packing; otherwise
present the missing proof as missing.

Replay: verify `sha256sum -c frozen.sha256`, install `tokenizers==0.21.4`, and
run `python s6_collision/experiment.py /path/to/pinned-gpt2-tokenizer.json` from
the parent directory. `result.json` contains per-case exact IDs and counts;
the pin, test protocol and source files in the parent directory are unchanged.
No S6 cases, live ranker/model, real WhatsApp, or deployed behavior tested.
