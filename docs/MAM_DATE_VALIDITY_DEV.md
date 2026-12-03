# MAM DEV: date validity without hiding source evidence

Question: with the same two retrieved memories, does separating record time,
effective time and revision lineage improve answers about a decision's
validity? The serving ranker and source text are out of scope.

Compare a typed control (filter project/event, receipt time and choose latest
confirmation, ignoring effective time and revocations) with a temporal
reader. Both see precisely the same two records in either order. The
structures are annotated, not extracted from their Spanish quotations.
The evaluation date and knowledge cutoff are independent. A record is
knowable at its receipt timestamp and actionable at or after its effective
timestamp. A revision remains valid until a matching effective revocation or
explicit replacement. A revoked replacement does not revive its predecessor.
Distinct current confirmations without lineage are a conflict; a proposal
alone cannot confirm a date. An unlinked revocation does not silently assign
a date or revoke an unrelated revision. Historical citations do not change.

DEV gate: exact active date/status must improve over the typed control,
lose zero correct control answers and mark zero stale dates active at
revocation boundaries. Check order invariance and identical source IDs/text.
Track results per independent case, not per permutation. Report coverage not
achievable from the two visible records separately. If the gate passes,
test Spanish extraction and real retrieval on an independently labeled DEV
set, with equal visible token budgets; do not promote code or use reserved
CONFIRM data. If it fails, stop and diagnose before another rule. No paid
models, deployments or changes to product behavior.
