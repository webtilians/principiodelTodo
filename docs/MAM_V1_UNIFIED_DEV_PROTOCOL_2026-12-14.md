# MAM-v1 integration — DEV0 protocol and repository audit (2026-12-14)

Base: master 55ecc6e59ac6e407cdc5c167abae0fd9839abe3f. This branch is research only; no live memory, deployment, paid inference, product schema change or CONFIRM access.

## Audit

All twelve MAM PRs are open/unmerged and target master. They change tests/observatory/docs only. They are not twelve independent replications; #248 inherits #247, #251 inherits #250, and #253–255 reuse the #252 reader and earlier fixtures. Do not merge the stacked diagnostics as a production architecture.

| PR | Code / finding | Integration disposition |
|---|---|---|
| 247 | tests/test_mam_link_gate_v3.py: hand-annotated link expansion | retain conditional discovery, not forced promotion |
| 248 | tests/test_mam_link_provenance_v3.py: Edge/Citation and supported() | bind claim to authorized original exact span; semantic entailment is separate |
| 250 | tests/test_mam_date_context_v3.py: extract() whole quote | extraction candidate only; lost a baseline hit |
| 251 | tests/test_mam_date_scope_v4.py: scoped() | enforce exact event scope; no global veto |
| 252 | tests/test_mam_date_validity_v3.py: Evidence, resolve() | separate event/effective date and observed time; no resurrection |
| 253 | tests/test_mam_date_spanish_e2e_v3.py: raw(), extract() | 8/17 unchanged, candidate loss first; do not promote |
| 254 | tests/test_mam_date_revision_lookup_v3.py: inspect_case(), directed() | bounded directed lookup candidate, not safe yet (3 stale-active) |
| 255 | tests/test_mam_date_visible_support_v3.py: observed_pair(), without_coverage_claim() | insufficient coverage is explicit; avoid universal abstention as success |
| 278 | tests/test_mam_intraday_mcp_v3.py: test-only _line projection | offset-aware timestamps; distinguish received from effective |
| 279 | tests/test_mam_historical_forget_v3.py: test-only projection | recheck active authorized originals; no forgotten source even historically |
| 280 | observatory/dev_mam_teams_cutoff_cases.py: interpret() | independent approval clock; actual approval handler only on pinned #274 |
| 281 | observatory/dev_mam_teams_conflict_budget_cases.py: reader(), observed() | retain conflict rather than tuple order; confirmation priority alone unsafe |

#274 selected-proposal confirmation is itself open/unmerged (c1cdad37cf94b440d639960a644c8d1dd1ee7573). #280/281 require its pinned checkout; ordinary master CI does not reproduce those experiments. #230 IAM protocol is merged (bb701f69); its subsequent baseline commit is not part of that merge. Reuse its contracts in later stages; do not reopen IAM reserved partitions.

Master inspection:
- src/infinito3/persistent_memory.py _rank (370–405) scans eligible statuses, weights lexical/vector/importance/confidence/recency/access; search (430–447) ranks ACTIVE and normally mutates access statistics. Use record_access=False and identical snapshots in comparative arms.
- src/infinito3/mcp_server.py _day/_line (232–246) truncates said_at to day; recall (449–468) filters active, selects related, then renders oldest-first. No verified currentness from top-k or ordering.
- src/infinito3/remote_teams.py recall (629–650), _shown (722–726), _memory_line (757–760) enforce readable space and render day/source/author; app decisions become proposals in remember. confirm (584–599) confirms membership, not a selected proposal. Do not synthesize human approval from app-supplied fields.
- Product baseline docs/INFINITO_PERSONAL_BASELINE_2026-12-09.md also identifies MAM as draft research.

## DEV0: contract, not performance benchmark

A standalone research module accepts structured candidate claims from a future extractor and a fresh authorized-original snapshot. No imports from test fixtures. It does NOT certify authority, semantic support or completeness itself: these are upstream trusted adapter contracts, not LLM-writable inputs. Exact original spans and ID/scope binding are rechecked. Distinguish received, effective, and approval time (aware datetimes); never substitute one for another. Explicit target-bound same-scope transitions only; never choose a tie by row ordering. A removed predecessor cannot reappear just because its successor is revoked. An unapproved proposal cannot create a confirmed state. If evidence coverage is not certified, distinguish last visible state from verified state. A forgotten or unauthorized original is excluded even for past queries. No cross-scope data.

Pre-code contract checks on new small constructed examples, not independent retrieval evidence:
1. same-scope explicit replacement, then withdrawal of replacement, does not revive predecessor;
2. same observed/effective times with competing values reports conflict independently of input order;
3. late receipt and late human approval are excluded from a prior knowledge cutoff; future effect excluded at earlier effective cutoff;
4. wrong scope, missing original, changed span, unverified claim, and missing approval cannot support a confirmed answer;
5. incomplete coverage cannot certify active/revoked; missing transition target does not certify resolution;
6. timestamps must include offset; equivalent instants compare equally;
7. bounded displayed evidence IDs (at most two) never claims verified resolution when the required source set cannot fit. Unknown is not counted as correct definite answer.

All checks must pass before moving to adapter work. Failure is DEV failure; do not revise prior diagnostic results. No score or superiority claim from DEV0. The structured inputs in DEV0 are manually specified for contract tests.

## Subsequent stages (not implemented here)

DEV1: integrate real read-only retrieval adapter on identical SQLite snapshots; explicit scope, source ID/span, verification, fresh authorization and active status at output time. Bounded directed lookup, no unvalidated link promotion. Build automatic extraction from original evidence and measure extraction errors independently. Teams approval adapter blocked until #274 reviewed/available; do not approximate receipt authority. Preserve the underlying original evidence, track derived links and invalidate caches on deletion.

DEV2: independently authored new cases (different generator/templates and annotators; include natural Spanish paraphrase, implicit revisions, adversarial same-scope assertions, missing links, wrong scope, equal-time conflict, forgotten sources). Compare strong lexical/vector/hybrid, hierarchy with fallback (not the failed M2 forced route), associative only, and combined. Fixed model, final context tokens, two-source cap where testing the diagnostic contract; equal retrieval compute comparison plus separate cost/latency frontier. No oracle labels to competitors. Ablate each mechanism, report paired gains/losses, false certainty, correct definite coverage, evidence recall, exact answer, conflict recall, authorization leaks, latency and resource usage. Freeze quantitative gates after DEV before sealed independent CONFIRM. Scale 1k/10k/100k/1M only after pipeline works and resource budget is approved; no production integration until independent evidence and explicit review.
