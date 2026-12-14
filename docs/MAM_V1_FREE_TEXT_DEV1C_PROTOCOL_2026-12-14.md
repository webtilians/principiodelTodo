# MAM DEV1c — free-text model proposal evaluation (2026-12-14)

Base master 8b864d2a94a2d2c7696182380959e7bdafd5da37, merge of #313. Its pre-merge CI: 734 passed / 51 skipped core, 1379 passed / 10 skipped server; all three workflows successful. DEV1b's 22-case assertions passed (14/22 strict vs 22/22 combined; only 8 positives). #312 post-merge workflows successful. #313 post-merge checks were in progress when branch created.

## Question
Can a local language model propose more correct claims from ordinary Spanish text than DEV1b, without an unacceptable increase in semantic false positives? Does the current grammar gate merely discard useful proposals? Do not widen production trust based on this study.

Research only, synthetic texts, no real user data, paid calls, model download, product integration or CONFIRM. No use of previous IAM reserved partitions. These new authored labels are DEV, not an independently reviewed or blind validation set. Freeze cases before harness. No training on them. If rerunning after prompt or verifier changes, label as exploratory rather than fresh evidence.

## Arms and metrics
Same isolated text and record receipt for all arms; no retrieval advantage or gold in prompt.
- R: existing combined strict/natural rule extraction.
- P: local model proposes at most one claim or null, structured JSON with explicit action, value, target UUID, timezone-aware effective timestamp and an exact uniquely occurring contiguous quotation. Validate structural shape, exact quote, clock and transition requirements only. This is a hypothesis, never an authoritative claim.
- V: same P output passed to existing DEV1b deterministic verifier; no extra inference. V accepts only its restricted grammar. For comparison with R, no R fallback in V. Report the resulting coverage tradeoff.
- Independently of these arms, compare every output to frozen DEV gold by exact action, value, target and normalized UTC instant; a structurally valid but wrong claim counts as a false semantic assertion. Gold is not a verifier and is never passed to the model.

Report positive exact extraction, negative rejection, false positives on negatives, wrong positive claims, abstentions, malformed responses, paired gains/losses vs R, elapsed model inference and input/output tokens when reported. One deterministic call per case, fixed prompt, temperature 0, seed 314, num_predict 256, num_ctx 4096. Model must already be installed on a loopback Ollama instance. Record actual model name and digest from /api/tags, require digest unchanged after run. No automatic download, remote fallback, paid provider or network use in CI. No retries; request failure invalidates run, no partial success claim. CI validates only harness with mock replies, not model performance.

Provisional DEV go to independently authored larger study (not deployment): P must gain at least 3 correctly extracted positive cases relative to R, lose no R exact positives, produce no false claim on negatives and no wrong positive assertion; zero malformed responses. Otherwise stop and diagnose. V is a safety diagnostic; explicitly report if it loses P's gains. Passing P is not a semantic authority certificate. For the next stage, independent human adjudication and unrestricted examples are required before designing a stronger verifier. No use of actual user memory.

## Reproduce
PYTHONPATH=src:. python -m observatory.mam_free_text_dev1c --model <already-installed-model> --output <new local JSON file>
Unit tests: PYTHONPATH=src:. python -m pytest -q tests/test_mam_free_text_dev1c_v3.py
