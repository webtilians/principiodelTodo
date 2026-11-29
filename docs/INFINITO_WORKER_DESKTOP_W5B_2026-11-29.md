# W5b — INFINITO Desktop background worker and owner panel

Extends W5a and the one-shot Claude Code review adapter in PR #215. W4 is still disabled by default. This is a pilot, not an enabled installation or production service.

## Owner controls

Once W4 has passed its isolated security/operational gates and is enabled on a test server, sign into /memory with your password, then open /memory/workers. The page registers a review-only worker for one project, shows its dedicated credential on enrolment, lists immutable job specifications, and provides explicit approve, cancel, verify, reconcile and revoke forms. It uses the existing password-authenticated cookie, CSRF protection, bounded strictly parsed form fields, escaped HTML, no scripts and no-store headers. Ordinary MCP clients can propose jobs only. The JSON owner API remains available for tests. Enrolment creates a new ID; refreshing the enrolment POST can create another credential, so do not repeat it and revoke any unused IDs.

## Windows Desktop

The tray menu now contains the worker status and controls: open owner panel, configure, start review worker, stop, confirm reconciliation, remove local credential. Create a local configuration JSON as in W5a (absolute paths, selected Python files, no token). Review it before importing. Enter only the dedicated worker token in the masked prompt. Configuration and token are sealed with the existing Windows-user DPAPI mechanism in worker.dpapi, separate from the device session; Desktop accepts only the configured product origin (places.SERVER). A different test server requires a deliberately configured test build; the portable CLI can be used with an explicitly trusted HTTPS test origin.

The background thread is explicitly started by the user and remains active while Desktop runs. It polls every ten seconds when idle, no inference or API token charges. There is no automatic restart on Windows logon, resume after pause, or restart after a crash. The single-instance Desktop app and exclusive worker-active marker prevent a second normal start in the same folder. Global pause, quiet-hour switch, sign-out and quit request cooperative stop. Quit waits up to six seconds before closing; interrupted operations leave the marker. The marker is also retained when a connection/lease/operation fails, so the owner must verify the server queue and attest that no other executor is running before manually clearing it. This is not a distributed process lock; do not run duplicate credentials or independent launchers. Removing the local token is not server revocation. No worker token, source, or path is logged or included in --check.

The persistent adapter is the deterministic static syntax/hash review. It has no subprocess, no source upload, no edits, and no model spend. The existing portable Claude review adapter remains separately opt-in, one execution with explicit consent to upload selected source and a chosen estimated USD cap; it is not called by the background service. Do not grant write permissions until a separate isolated adapter and durable budget/consent policy exist.

## Tests and remaining gates

Run `python -m pytest tests/test_desktop_workers_v3.py tests/test_worker_client_v3.py tests/test_worker_claude_v3.py tests/test_remote_workers_v3.py -q`. Windows Desktop CI includes real DPAPI tests and packages the worker client. Tests simulate network/model responses, include actual local files and authenticated ASGI routes. No real server or model call or PC installation is performed.

Before use: independent security review, rate limiting, backup/retention and restore reconciliation, actual Desktop install and test in disposable account/project, verify real cancellation, credential revoke, Windows shutdown, network loss and no unauthorized spending. Then build W5c: bind exact human-approved task instructions and a verified base commit to an immutable code.prepare spec; isolate code writing in a disposable worktree or sandbox; enforce operation-level authorization, durable budgets, process-tree termination and independent artifact validation; no auto merge/deploy. W6 supervisor autonomy comes after these gates.
