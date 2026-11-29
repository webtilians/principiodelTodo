# W8 — Device execution bridge (check-in pilot)

W8 extends W1–W7 with a device-bound worker rather than treating sensor events as orders. Existing Device API sensors and memories are unchanged. This pilot only executes a direct, owner-approved device.check_in job. It does not turn on lights, change device settings, read sensors, locate a phone, unlock doors, operate a vehicle or robot, or execute arbitrary code. A successful check-in proves that a client presenting both credentials responded, not that hardware is healthy or that a physical operation occurred.

## Identity and authorization

The owner registers a device through the existing OAuth device sign-in and sends its first permitted event to bind the device ID in devices.sealed. On the authenticated /memory/workers owner panel, enter that device's OAuth client ID and explicitly authorize check-in. The server checks the connected device in the same account, creates a separate immutable worker with the exclusive device.check_in capability and project device:<worker-id>, and issues a 30-day device-worker-v1 grant. The derived worker storage key, not the memory key, is wrapped in the worker grant. The owner stores this credential in the eventual device's secure OS credential store; the current pilot does not implement native storage.

Ordinary worker credentials cannot call the device route, and existing sensor tokens alone cannot execute orders. Every device request requires both the live device OAuth access token and the new worker credential. The server validates account, client ID, registry device ID and derived key before accessing the worker repository. No identities are trusted from request JSON. Owner revocation disables the worker and drops its grant. Disconnecting a device via Grants.drop_client removes its bound execution grants too; the obsolete worker registry entry remains visible and should be revoked in the owner panel. Token expiry, missing/mismatched registry entries or loss of either credential blocks further requests. A device's ordinary sensor consent settings are not execution permissions. Explicit worker revocation is required when removing execution consent; token renewal alone does not create a new worker.

## Protocol

With the existing W4 pilot flag enabled on an isolated HTTPS test deployment only, an assistant proposes via worker_propose with capability=device.check_in, project=device:<worker-id>, trigger=direct, and a unique request_key. The owner approves the exact job. The server refuses scheduled or supervisor-originated device jobs, other projects and mixed capability registrations. It will not infer actions from sensor observations.

POST /api/devices/v1/work:

- Authorization: Bearer <live device OAuth access token>
- X-INFINITO-Worker: <dedicated device worker credential>
- Content-Type: application/json

The client uses the existing lease/fence claim, heartbeat and report protocol. It targets the approved job ID. The result is a bounded completed/failed/unknown acknowledgement with no arbitrary artifact content. Completion is placed in review and a separate owner decision is still needed. Lost claim/heartbeat acknowledgement stops execution; the existing bounded identical-report retry is allowed. No automatic retry of an uncertain job, no policy auto-approval or paid model calls. Credentials must never be copied into chat, logs or URLs.

For a test operator with both credentials on the same trusted machine, the portable one-shot client can run:

    python -m infinito3.worker_device HTTPS_ORIGIN WORKER_ID APPROVED_JOB_ID

The CLI prompts for credentials with echo disabled and keeps them only in process memory. No native device app was installed or changed. Actual mobile integration should use the existing OAuth refresh mechanism, a secure credential store and explicit local consent; native code can reuse the protocol. Do not export an existing production device token merely to demonstrate the pilot.

## Future capabilities

Introduce each separately, starting with low-risk, reversible actions with explicit bounded parameters and local consent. Never accept free-form shell, arbitrary URLs, physical-control commands or sensor events as executable instructions. A real actuator requires its own device-side permission checks, independent state verification, local stop mechanisms, idempotency at the device and threat review. The check-in route is not a generic actuator or proof of hardware integrity. Vehicles, locks, heat, robots and other consequential systems require separate safety controls. W6 authorization and W7 learning do not extend permissions.

## Validation and limitations

Tests in tests/test_remote_workers_v3.py exercise the real in-process authenticated ASGI routes with synthetic accounts, grants and device registries; no actual phone, home automation, model calls or production server. Tests check dual credential authorization, cross-account/device refusal, dedicated capability scope, owner approval, idempotent protocol, revocation, disconnect and portable client lifecycle. W4 remains off by default. Before enabling a real pilot, finish the outstanding security/rate-limit/backup and reconciliation review, test actual native-device authorization and cancellation, and avoid logging credential headers at proxies. Existing registry and grant stores are separate from the sealed worker snapshot; a concurrent disconnect may race an in-flight check-in. The pilot has no physical side effect and must not be treated as a transactionally fenced actuator.
