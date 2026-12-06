# DEV-PROV-13: open two evidence links in one round trip

Question: can an assistant open the same two short evidence quotes as in #270
without reading the text of both memories again? Compare from the same
authenticated initial recall, same IDs and two 45-word citation slots. Control:
two whole get_memory responses, then verify the source in the fixture.
Candidate: one bounded projection over the same active store and independent
source readers. It is carried on the existing authenticated tool in DEV,
not a new registered endpoint or a production artifact resolver.

Frozen pairs:
- Actual simulated-worker proposal and actual verifier acceptance: two quotes.
- Actual simulated-worker proposal and owner reconciliation: two quotes but no
  claim of verifier acceptance.
- Original approval recollection corrected before opening: only the proposal.
- Imported free-text source label without a binding: do not certify its claim.
- Other synthetic account: neither input ID opens evidence.

Gate: exact citation/status parity in all five pairs, zero unauthorized or
stale citations, <=600 output characters in the second response, one call
instead of two, and report full first-plus-second response characters. The
first response itself does not count as an opened citation. Count tested
fixture resolution only, not latency, tokens, deployment, unrestricted inputs
or superiority to other products. If successful, implement once a durable
link store has a contract for authorized, bounded, and versioned opening.
