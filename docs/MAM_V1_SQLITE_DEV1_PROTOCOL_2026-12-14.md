# MAM DEV1a — SQLite retrieval bridge (2026-12-14)

Base master 482106fdd14cd87c1987d3d15d9867bf7c9e2644, merge of #310. PR head workflows 49281858222, 49281858034, 49281858194 succeeded; merge push workflows 49289404128 and 49289404086 succeeded. Resolver and tests blob hashes match the reviewed head. #274 is still unmerged.

## Scope and pre-code contract

Research only, synthetic isolated stores; no production API or schema changes, no personal data, no CONFIRM or paid calls. Reuse DEV0 resolver, not the earlier fixture readers. Use actual SQLite search with record_access=False, exact get by ID and fresh active-status checks. An external trusted adapter supplies the scope/authority grant for each original; metadata or text cannot grant itself access or human approval. DEV1a is not an authorization system: the caller must supply an isolated store for one account and grants from a trusted source. No claim of atomicity under concurrent changes. No persistent derived cache. Stored created_at (naive UTC in current store) is a receipt proxy, not a server attestation.

Implement a narrow deterministic Spanish grammar:
- Vigente desde <ISO8601 offset>: <value>
- Sustituye <UUID> desde <ISO8601 offset>: <value>
- Revoca <UUID> desde <ISO8601 offset>

Exact full-text matches only; missing offset, malformed UUID and trailing unsupported clauses are out of scope. In this DEV grammar value is a single identifier token, not arbitrary prose. This is automatic parsing of a constrained format, not a general natural-language extractor or verified semantic entailment. Authorized records only; unapproved proposal or unverified authority cannot be promoted. No approvals synthesized; Teams integration waits for #274. Always pass coverage_certified=False: neither two results nor a directed probe proves completeness.

Baseline: one real SQLite query top-2. Candidate: same query + at most one directed search using the anchor UUID to find a replacement/revocation explicitly targeting that anchor, or one exact get of the target when the anchor is a transition with target absent. No promotion unless original and exact scope check pass; never replace an already eligible second claim, only empty/unparseable/out-of-scope slot. A candidate found but not provable stays unresolved. Both arms expose at most two source IDs; report exact candidates and separate lookup count, no comparison of final LLM accuracy. The internal search pool is at most five returned records per directed call, not a bound on SQLite's full scan.

Tests fixed before code:
1. Strict grammar and offset, reject free text, proposal and untrusted authority; source exact span, no supplied effective label.
2. Actual SQLite rank plus directed revision recovery from distractor; baseline vs candidate evidence IDs, no verified currentness, no persistent access-stat change.
3. Wrong-scope or unauthorized revision cannot replace evidence; no promotion over valid competing claim.
4. Reverse target lookup and missing/deleted original; a new query cannot surface forgotten source; fresh get rejects inactive or changed source.
5. Equal-time conflict and explicit transition route to DEV0 resolver, same display cap. No definite active/revoked with incomplete coverage.

Pass criteria: all contract tests; no scope leaks, no access count mutations, no evidence cap violation, no falsely certified currentness. Failure is DEV failure; do not call passing this a retrieval benchmark or general MAM superiority. Next after tests: general extraction, stronger baseline and independently authored paired cases, then actual coverage/provenance semantics. No merge/deploy performed by this branch.
