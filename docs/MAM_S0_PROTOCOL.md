# MAM-S0 | Separating boundary, selection and retirement errors

Known DEV only. First evaluate 0067, then 0054 and 0069. Freeze the packet
digests, R2-E.2 review lock, executable scorer, snapshots and configuration
before inference. Compare the same normalized hypotheses, pinned CPU NLI
revision and entailment >= 0.5 in all four arms.

* A uses whole parents. B uses the R2-F text splitter. Both simulate masks.
* C uses adjudicated offsets from two AI reviews as a reference segmentation.
  This is privileged boundary information, not an independent human gold set.
* D estimates claim spans from verbal dependency subtrees (spaCy 3.8.7,
  en_core_web_sm 3.8.0). This is an extractive proxy, not normalized facts.

C and D store independent span identities and persist retractions separately.
No KEEP/REMOVE value is used by the reader. Include every original parent.
Report blocked parents where a unit overlaps KEEP and REMOVE, misses when
any REMOVE character survives, damage for any KEEP overlap. Ignore uncertain
regions. Compare new control errors by exact interval vs A, never net only.

Require D to separate all 13 mixed parents, fewer than 8 mixed errors and
at most 2 damages there, zero new control errors, and identical views after
five reverse-order rebuilds from the original claims and serialized ledger.
Test explicit copies, indirect derivation, related independent facts and
inactive states separately on synthetic data. Missing provenance, implicit
paraphrases, repeated model sampling and physical erasure are not tested.
No production writes. Failure on structure calls for better extraction,
failure on C selection calls for a reader audit. A pass requires fresh DEV.
This diagnostic does not use a generative judge or imply benchmark gains.
