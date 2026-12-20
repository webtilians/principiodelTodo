# INFINITO MCP tool latency — pilot, 2026-12-20

## Scope and method

A sequential pilot against the live connected INFINITO MCP service through its ChatGPT connector. Wall-clock elapsed time immediately before/after each awaited call, in milliseconds. There were five repetitions per scenario (rotated through a fixed sequence), no concurrent calls initiated within the pilot, no cache flush or dedicated server. Other background clients may have been active. The timings include connector overhead and network; they are not server-only timings, nor timings of LLM reasoning. No production writes, deletions, secret reveals, photo requests or external jobs were performed by the benchmark. Personal queries, IDs, response contents and credentials are omitted from this public report.

18 of the 48 connector-exposed tools were exercised (19 scenarios including two recall variants). The remaining tools require representative workloads, specific existing resources, access to the relevant feature, or writes; instrument their normal authorized execution or use a disposable test account. The two incorrect parameter cases (HealthKit identifier and task state; five calls each) were corrected and rerun. They remain marked as application errors in the raw metadata, not as service failures. Valid sample: 95 calls. With n=5, the observed maximum is reported, not a population p95.

| Scenario | min ms | median ms | max ms | first valid result chars |
|---|---:|---:|---:|---:|
| briefing | 22724 | 23556 | 23637 | 46181 |
| list_memories | 439 | 471 | 631 | 210255 |
| recall_project | 413 | 464 | 645 | 7043 |
| list_memories_page | 393 | 459 | 566 | 11992 |
| recall_general | 389 | 445 | 531 | 4354 |
| device_timeline | 375 | 414 | 465 | 1257 |
| reflection_context | 388 | 409 | 494 | 8283 |
| photo_search | 328 | 408 | 706 | 188 |
| reflection_due | 350 | 389 | 422 | 153 |
| overview | 374 | 385 | 494 | 42397 |
| people_search | 345 | 376 | 386 | 228 |
| get_memory | 263 | 287 | 312 | 419 |
| company_list_orgs | 198 | 283 | 303 | 260 |
| task_list_corrected | 204 | 257 | 306 | 21 |
| health_types | 219 | 249 | 320 | 5106 |
| reflection_history | 206 | 244 | 1705 | 1531 |
| health_samples_corrected | 210 | 222 | 274 | 3847 |
| shared_memories | 193 | 218 | 228 | 160 |
| reflection_list | 154 | 212 | 321 | 2918 |

The briefing scenario accounted for 77.8% of cumulative elapsed time in this particular valid workload (116.5 s of 149.6 s). The fixed weighting is artificial and should not be read as a production usage share. The current recall median was 445–464 ms. The filtered list response contained about 210k characters; connector response character count is indicative, not a measured wire byte or model-token count. Paged lists were bounded by a requested 12k chars. Several tools had smaller or empty results, so these numbers do not characterize larger workloads.

## Server instrumentation

Measure every MCP tools/call at the middleware boundary: remote, Google endpoint, local stdio. One line on stderr per completed, errored or cancelled call. Prefix `infinito_tool_latency `, then JSON with schema version, surface, known tool name (unknown names map to "unknown"), outcome and duration_ms. New tool names should be added to the allowlist. No arguments, response content, account/app IDs, URL, credentials or exception message are written. No response/schema changes. Stderr is safe for stdio; never send metrics to stdout. Toggle with `INFINITO_TOOL_TIMING=off`. The timer is monotonic. "returned" means the middleware returned an MCP result without its error flag; domain-level refusals encoded as normal text are not classified as successful business operations. An exception or cancellation is never swallowed. Process crashes and calls that have not finished cannot emit a completion event.

The measurement includes downstream middleware, dispatch, handler and in-process waits; it excludes authentication before dispatch, outer serialization/network and agent reasoning. Accumulate under normal traffic for at least 24h and report count, p50, p95, max, total time and failures per tool (p99 once n>=100). This is an aggregate process-wide operational log, not a per-user usage dashboard.

```bash
journalctl -u infinito-remote --since '24 hours ago' -o cat | python observatory/tool_latency_report.py
```

Actual logging depends on deployment and the service retaining stderr. Check the first emitted event after rollout; compare before/after with the same workloads and versions. Do not copy entire system logs to external services.

## Investigation order

1. **briefing**: inspect and profile the open-item matching and new-vs-earlier contradiction comparisons. In AgentMemory.briefing, the open-item loop uses dict.setdefault with an eagerly computed words_of default; a cache hit still performs the work. The new-vs-earlier loop also repeatedly scans prior memories and compares text. These are candidate hotspots from source inspection, not yet timings of the specific phases. Freeze representative fixtures of increasing size, profile each stage, preserve byte-identical answers under fixed timestamps and ordering, including uncertainty/contradictions. Avoid disabling or truncating the evidence to make it look faster.
2. **Response size**: compare list_memories vs list_memories_page; inspect the large result and overview/briefing context size, measure real token counts and completeness before adapting defaults.
3. **recall**: separate permission checking, sealed memory store access/decryption, ranker and cache, associations, guidelines, reflections and response serialization. Measure cold/warm, filtered/unfiltered, varying memory volume, and realistic concurrent agents. Protect retrieval quality and association regressions.
4. **Writing and integration tools**: use production telemetry from normal authorized operations, plus controlled synthetic canaries for writes and deletes on isolated test data. Report both counts and slow tails, never benchmark secret access with real values.

## Acceptance

- Metadata-only logging preserves the MCP response, its error status and cancellation semantics.
- Every advertised current tool has its fixed name covered by the allowlist. Unknown client names cannot be logged verbatim.
- Regression tests cover error handling, discovery exclusion, broken stderr, opt-out and summary statistics; the real HTTP integration test checks emitted events from normal calls.
- Compare server-side and connector-side measurements. No production latency improvement is claimed from the pilot alone.
