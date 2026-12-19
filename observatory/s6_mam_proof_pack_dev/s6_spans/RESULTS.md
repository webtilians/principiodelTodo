# DEV #377: exact evidence spans

At the same 2,000-token cap (full prefix included), three order-preserving
payload policies were evaluated on 24 new synthetic Spanish cases with 512
candidates each. The actual S5 packer gave identical results in fast and slow
modes; reversing input arrival and then canonicalizing left results unchanged.

| Payload | First action supported | Second proof correctly present/withheld | Access retained | Fully correct | False second proofs admitted |
|---|---:|---:|---:|---:|---:|
| Verified reference, full source | 6/24 | 16/24 | 24/24 | 4/24 | 0 |
| First change-like sentence | 24/24 | 4/24 | 24/24 | 4/24 | 20 |
| Exact excerpt from verified reference | 24/24 | 24/24 | 24/24 | 24/24 | 0 |

For the verified-excerpt arm, the second claim was supported in the eight
cases with valid references and withheld in the sixteen cases where the
provided reference failed validation. Withholding is not a negative factual
assertion about the original event. The naive arm used a quotation rather than
the operative line in four cases, and accepted all 16 invalid references as
if they were proof. The full-source arm had the same verification as the
excerpt arm, so this control separates the token saving from eligibility.

The exact excerpt travels with a source ID, full-revision SHA-256, and UTF-8
byte range. The hash checks revision consistency against the given pointer;
it does not authenticate the issuing party. Scope, date, issuer, selected
clause and clause type come from supplied fixtures. This passes the DEV
gate, not autonomous excerpt discovery, access controls, live S6, or generated
answer quality. Next falsifier: discover excerpt boundaries without fixture
pointers, then replay amendments, quotes and split clauses independently.
No deployment or protected tests.

Verify `sha256sum -c frozen.sha256` in this directory and run
`python s6_spans/replay.py /path/to/pinned-gpt2-tokenizer.json` from its parent
with `tokenizers==0.21.4`. See the parent protocol for tokenizer/source pins.
