# MAM-S1.2 | Synthetic write-time attribution

[Preregistration](https://github.com/webtilians/principiodelTodo/blob/0d773e20d40d355e3a11feacf04f95095f7e3e8a/docs/MAM_S12_PROTOCOL.md)
· [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/50037263709)
· [Model run](https://github.com/webtilians/principiodelTodo/actions/runs/50037346209)
· [Prediction audit](https://github.com/webtilians/principiodelTodo/actions/runs/50037534508)

Nine tests passed. Freeze and inference used f2268fe55ea728583eaa0c2dbc7ca8494901ac05
and input digest 0aa6af03ea3293a5eb2cdd52a99c2c0336b730cd898edcb4c6de44859f75aa57.

| Arm | Known details linked /48 | Independent /24 | Abstentions /24 | Ambiguous links | Order changes | Misses | Damage on known facts |
|---|---:|---:|---:|---:|---:|---:|---:|
| A independent only | 0 | 24 | 0 | 0 | 0 | 48 | 0 |
| B author labels | 48 | 24 | 24 | 0 | 0 | 0 | 0 |
| C Luna at write | 48 | 24 | 21 | 2 | 1 | 0 | 0 |
| D Luna review | 48 | 24 | 20 | 2 | 2 | 0 | 0 |

**Reject C and D.** Both improved known-detail coverage over the minimal
unlinked baseline. A uses no semantic reasoning at deletion. B is an upper
bound by construction. The ambiguous rows are scored separately, so zero
damage on labelled facts cannot establish safe deletion. Pending items
remain visible to the experimental ledger. No real data was deleted.

C consumed 5,290 tokens in 15.436 s and D added 7,140 in 12.525 s (two workers).
Review corrected zero links and introduced one error. Deterministic scoring
including five restorations per query took about 0.025 s per arm on CI.

## Ambiguity audit

Output SHA-256 6b6582b8ec6cf899c9e0078357a7942579967d449eb2872d8ad3abb87fb68528.
Dossier indices are zero-based.

* 10, both presentations: "One visit takes forty minutes." was linked to
  the cave tour even though the blood donation was also possible.
* 11, reversed candidates: the untitled confirmation was treated as
  independent instead of unresolved.
* 5, reversed candidates: review changed the parking observation from
  unresolved to independent, the only regression.

Twelve independent scenarios, two candidate lists each. Candidate order
changed but event chronology and IDs stayed fixed. No causal inference
about order vs sampling. Input facts were already segmented, candidate
events known and forget targets supplied. No claim about end-to-end
retrieval, implicit leakage, physical erasure, or superiority to S1.1.

The experimental ledger supports alternatives of joint requirements.
Removing one source preserves a fact backed by another. Whole-fact removal
uses explicitly supplied mention IDs. Finding all such IDs remains open.
The scope check assumes a trusted caller and one ledger per scope.

Next freeze paired ambiguity controls with identical wording, adding one
disambiguating statement only in the second condition. Require the writer
to cite evidence that uniquely excludes competing candidates before a
link may propagate retirement. Test review with new evidence separately.
