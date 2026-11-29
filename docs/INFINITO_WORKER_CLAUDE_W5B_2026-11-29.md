# INFINITO Workers W5b — Claude Code review pilot

The first Claude adapter is implemented in src/infinito3/worker_claude.py, on top of W5a. It runs the actual locally installed native Claude Code CLI in print mode, once per explicit local launch. The ordinary deterministic review client remains the default.

## Preconditions

Use only a disposable test project, after the W4 server security/operational gates have been met in an isolated test environment. A separate Claude installation/account configured by the user must support the flags documented in the current official CLI reference (https://code.claude.com/docs/en/cli-reference). Run the CLI's normal sign-in yourself. INFINITO does not collect or intermediate Claude credentials. Authentication and billing compatibility must be checked on the real installation; inherited Anthropic and Claude Code provider overrides are removed, but the CLI's own configuration and managed policies still apply. Do not run under unreviewed managed hooks or settings. No claim of an OS sandbox is made.

Enroll a worker with code.review and only the chosen project. Use the local W5a configuration with exactly the source files you consent to send to Claude. Do not include confidential source unless authorized; never include credentials. From an installed test package, with your own native Claude binary:

```
python -m infinito3.worker_client CONFIG.json --once --claude-exe ABSOLUTE_BINARY_PATH --budget-usd 0.20 --allow-source-upload
```

The 0.20 USD value is illustrative, not a configured or authorized spend. The operator must explicitly choose a cap on each launch. This is a Claude CLI client-side cost estimate, not a hard billing guarantee; subscription usage can also be consumed. The worker does not use bare mode because it does not support the subscription login. The actual process has not been launched by this PR.

## Boundaries

- The server can request only a structured code.review operation. The selected local files, binary, consent and budget are set locally; no remote prompt or arbitrary command is accepted. No code.prepare or source modifications.
- The client reads at most 128 KiB of UTF-8 source JSON for the model, in a temporary empty working directory. It passes a fixed review prompt to a native binary using argv, never a shell. Uses safe/restricted mode, empty built-in tools, deny MCP tools and empty strict MCP configuration, disables Chrome/session persistence, denies permission prompts, one turn. These are application-level controls; managed policies and the installed executable remain trusted.
- A 180-second limit and lease checks while running, output size limit and direct process termination on failure. On POSIX a new process group is terminated; on Windows the direct executable is killed, not a proven process-tree boundary. Do not enable write-capable agents on this basis. A provider request may already have been billed when cancelled.
- The response must be a successful structured CLI result with an estimated cost within the explicit local cap. It produces a local JSON review with source hashes and cost; only the SHA256 reference is returned to INFINITO. Model output is untrusted and must be independently verified. No automatic patch, commit, merge or deploy. Any ambiguous post-launch failure stops the client without retrying the model call.
- W5b still needs native Desktop integration, owner registration/approval UI, secure worker-token storage, single-instance service, durable recovery, actual on-PC Claude test, stronger isolation/termination, and immutable approved task content plus write-enabled isolated worktree adapter. A real unattended paid worker requires an additional durable per-user budget authorization mechanism. No permanent service or spend is enabled.

Tests use a simulated CLI process and an injected runner; no calls to Claude or the real server are made. See tests/test_worker_claude_v3.py.
