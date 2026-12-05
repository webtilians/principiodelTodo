# DEV-PROV-05: proposal history after review or receipt loss

Use the real W5c artifact and local worker receipt with a fake model and fixture
Git project. The #266 prototype accepted only state "review". Compare that
filter with a projection that keeps proposal, review, and historical checks
separate. Keep a test-only scoped reference ledger; both Git equality and the
identity of the person who applied a change are out of scope here and must
remain unknown. The reference is random, private to the account/project,
and stores a verified boolean and capture time, never code, path, digest of
source bytes, attachment or personal URL. Nothing changes in the real APIs.

Frozen cases:
- Before review: proposal checked from the real report and artifact; review pending.
- After accepted / rejected: same report and artifact still witness the proposal;
  review changes to accepted / rejected, not a claim of application.
- Copied opaque reference in actual free-text AgentMemory source: no authority.
- Other account or project: no resolution (local fixture, not an OAuth test).
- No live receipt: only previously recorded verification is shown as historical;
  with neither a receipt nor a verified record, show unknown.
- Actual encrypted Worker backup/restore: the review receipt enters quarantine.
  It cannot establish current execution; a prior separately verified reference
  may report only the historical proposal. No fresh reference may be created
  from the restored uncertain receipt.

Count transitions, unsupported live claims, and disallowed output fields.
This experiment does not decide how to retain or erase reference records in
production. Next gate: use the real authorized read/forget/pagination surfaces,
bound reference lifetime, and check a two-citation rendering.
