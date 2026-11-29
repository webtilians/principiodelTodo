# W9 — Shared model inference gateway (single GPU lane)

W9 introduces an opt-in, separately hosted service for shared, self-hosted
model inference. The cognitive runner can use its existing OpenAI-compatible
provider; workers with an authorized inference credential can use the same
interface. Weights are managed by the model server, not loaded by this
gateway. A real GPU, backend, model license and deployment are not included.
There is no central hosted worker executor or new connection to the W5
Claude adapter; those are distinct capabilities.

## Architecture

    Per-account cognitive runners / authorized model clients
                      |
              HTTPS reverse proxy
                      |
      independent W9 gateway (127.0.0.1:8792)
                      |
        bounded FIFO / one global inference lane
                      |
          fixed numeric loopback model ports

The service does not open memories, worker snapshots, OAuth account keys or
Vault. Each request's account is authenticated via a separate manually
provisioned inference token. Only its configured model aliases are allowed.
Never reuse a device, memory, Claude, or worker credential for inference.
No request can choose a URL, actual backend model, session, tools, streaming,
provider credentials, or a paid fallback. The model server must be local,
trusted, isolated from direct client access and configured to respect context
and output limits. For sensitive data disable prompt/result logging,
cross-tenant prompt/KV reuse and persistent sessions at the backend. Gateway
request separation is not a proof of backend/GPU isolation.

## Isolated test deployment (Linux)

Install the package with its MCP extra in a separate environment (for
Starlette, AnyIO and Uvicorn). An operator creates a private configuration
file (0600) and private state directory (0700), owned by the unprivileged
service account. Generate a different high-entropy URL-safe random token per
pilot account using Python secrets.token_urlsafe(32), store the token in the
client secret store and put only its SHA-256 hex digest in the config. Do not
send tokens to chats or logs. Account IDs here are an operator mapping, not
automatically synchronized with INFINITO's account database.

Example, replace the illustrative digest with the real one and choose
model IDs and ports according to installed model servers:

```json
{
  "models": {
    "observer-small": {
      "backend_model": "installed-model-id",
      "port": 8080,
      "max_input_bytes": 65536,
      "max_output_tokens": 2048
    }
  },
  "accounts": {
    "pilot-a": {
      "token_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "models": ["observer-small"]
    }
  }
}
```

The backend must actually speak the local OpenAI-style
POST /v1/chat/completions contract, accept max_tokens and stream=false,
provide one choice with text and stop/length finish reason, and report
prompt_tokens and completion_tokens (including any reasoning). Use a
compatible, independently tested local server. The operator sets the
backend's model/context limits and ensures only this gateway calls it. Model
residency, GPU allocation, unloading and multiple-model VRAM fit are backend
configuration concerns, not automatic features here.

Launch explicitly on the isolated machine:

    INFINITO_SHARED_INFERENCE_ENABLED=1 python -m infinito3.shared_inference_http /private/w9.json /private/w9-state

It binds only to loopback. A Linux process lock enforces one instance per
private state directory; all launchers for the same GPU lane must use that
same directory. Run one gateway instance, one lane, no other callers of the
backend; do not enable multiple Uvicorn workers or independent state dirs
for the same hardware. Use a separate HTTPS origin and an authenticated
TLS reverse proxy with request body, header, connection, time and rate
limits. Configure the proxy not to log bodies, Authorization or replies.
Do not expose the backend ports. This PR includes no production proxy
configuration, systemd installation, accounts or GPU provisioning.

## Cognitive runner compatibility

Use an existing authorized profile route with provider=openai, model set to
the allowed alias, base_url=https://YOUR-INFERENCE-ORIGIN/v1, key_name
pointing at the separate inference credential, and input/output limits
compatible with the operator catalogue. Do not set reasoning_effort for this
narrow pilot. If the account has operator-authorized zero *API* charge, the
existing free remote route requires both prices zero and free_only=true.
That does not mean GPU electricity, hosting or service is free. The operator
must explicitly authorize use and actual charges; this service does not
implement billing. Disable fallback for the pilot to avoid unintended paid
routes. The current profile UI catalogue is unchanged: configure the route
through the existing local profile mechanism with normal authorization.
Never point a remote cognitive runner at a public plaintext HTTP endpoint.

The sole HTTP interface accepts model, messages (user, or system then user),
and max_completion_tokens. It emits a compatible nonstreaming response
with usage. No client-selected provider, arbitrary options or persistent
chat. There is no automatic replay. The gateway makes a fresh request for
each inference, without forwarding its tenant ID or credential to the backend.

## Capacity and failure behavior

- Up to 256 configured accounts and eight aliases; a single global inference
  lane regardless of the number of aliases. One outstanding admitted request
  per account; FIFO between accounts. Maximum 24 queued, 25 bounded ingress
  requests and a 30-second queue wait. Requests not yet dispatched may get
  a 429; rejected requests never reach a model. This bounds work, not equal
  GPU-time allocation across heterogeneous requests.
- 256 KiB JSON body, 10-second request-body deadline, per-model input byte
  and output-token ceiling, bounded backend response. The backend HTTP
  socket has a 180-second timeout, not a guaranteed total runtime. The backend
  must enforce a real context and total execution limit. Model-provided usage
  is validated for shape and output bound but is not independently metered.
- Prompt/response content resides only in process memory; no persistent
  queue or response cache. Aggregate counters in memory have no external
  endpoint. Sensitive bytes may still reside in OS memory/swap, backend
  state, crash dumps or operator logs unless those are separately secured.
- A durable exclusive marker is written before dispatch and removed only
  after a valid response. Any ambiguous failure blocks the entire lane and
  returns 502; later requests get 503. If a marker is left, restart refuses
  until the operator stops all gateway instances, independently confirms
  all model backends idle or restarts them safely, investigates and removes
  the marker. Never remove the marker while a backend may be running.
  This is conservative availability trade-off, not physical cancellation.
- Lost client response after a completed call is not deduplicated; clients
  must not automatically replay ambiguous outcomes. There is no account-level
  durable usage/reservation ledger, automatic token refresh, online key
  revocation, billing or rate quotas. Config changes require controlled
  restart. W10 will address those, with hard limits before dispatch.

## Tests and next gates

`python -m pytest tests/test_shared_inference_v3.py -q`

Deterministic tests use a fake backend to verify serial concurrency, per-account
request separation, queue timeout, immutable model catalogue, token scope,
strict request validation, fixed local transport, ambiguous failure latch,
single-instance lock, authenticated ASGI and the existing cognitive provider
response contract. No real model/GPU measurements or cloud calls. Server extras
are required for ASGI tests; core tests run with standard library and pytest.
CI must pass. Before a real multiuser pilot measure throughput, context and
VRAM for chosen models, test isolation at the actual backend, implement rate
limits, secure provisioning/revocation, durable usage accounting, backup and
operator recovery, and connect the hosted worker executor. Do not use synthetic
test results to estimate paying-user capacity. W10 adds persistent tenant
quotas and admission/accounting before any service plan or paid rollout.
