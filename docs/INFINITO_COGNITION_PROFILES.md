# Cognitive Engine profiles — phase 1

This is an opt-in, local-runner configuration, not a hosted inference service or subscription. Legacy configs are unchanged until the owner applies a profile.

## Quick start (PowerShell)

```powershell
python -m cognition pause
python -m cognition profile example | Out-File -Encoding utf8 profile.json
# Edit profile.json to match installed models and supported context sizes.
python -m cognition profile apply profile.json
python -m cognition profile show
python -m cognition status
# After reviewing the routes and provider spending limits:
python -m cognition authorize
python -m cognition resume
python -m cognition review
```

The example uses the previously used local Ollama model qwen3.8-motor; it is not downloaded automatically. Verify with ollama list first. The owner may use any supported OpenAI-compatible loopback endpoint. A profile change revokes live authorization and preserves the legacy configuration and PAUSED flag. To return to the legacy setup: pause, profile clear, inspect status, then explicitly authorize and resume.

## Profile contract

- mode: local (loopback HTTP inference only), cloud (remote HTTPS inference from the local runner), hybrid (both).
- payment: free (zero configured API cost, explicit free_only for every remote route), byok (own API key and price ceilings); managed billing is not implemented and rejected.
- monthly_limit_eur: local-runner calendar-month limit on top of the existing daily budget. This is an estimate, not a hard external billing guarantee; configure provider-side spend limits too. For free routes the owner must independently verify the actual free tariff and quota enforcement. A price of zero in a profile cannot make a paid endpoint free.
- frequency: daily (one scheduled review per day, no observer watch), night (review plus study within night_hours, default [4,8]), continuous (hourly tick and threshold observer checks, not a continuous daemon). Manual review remains an explicit override of the schedule.
- routes: all four roles, one to four ordered routes each. Each route identifies provider (openai-compatible or anthropic), model, prices per million USD, context size in characters, max output tokens, optional endpoint, environment-variable name, timeout and reasoning effort. No API key values in profiles. For Anthropic use its default endpoint and environment variable.
- fallback: when enabled, try only listed alternatives, within budget, after definite rejection such as quota/rate limit or missing credentials. Never automatically resend after ambiguous transport failure or malformed/unfinished response. Context/output are bounded by the smallest active route; actual call model and route index go into the diary.

The existing INFINITO memory connection is unchanged; local inference does not imply local memory storage. Remote endpoints must be trusted by the owner, since they receive relevant memories. The example is single-runner, not synchronized between machines. Global multi-device budget enforcement, hardware discovery, graphical configuration, web per-account policy sync, hosted scheduler, provider catalog/verification, secret vault and managed billing are follow-up phases. No cloud hosting or subscription is enabled by this change.


## Authorization and web integration contract

Profile authorization is tied to the exact profile, memory server and cost settings. Editing any of these invalidates consent, including for already configured profiles from #209: explicitly authorize again after reviewing the changes. The runner rejects a stale configuration loaded before it acquires the execution lock. This is a local consent binding, not a cryptographic authorization against someone who controls the local files.

Revoking never waits. `deauthorize` is saved at once, also while a review or a night study holds the execution lock, and `pause` writes its file at once too. A live run checks the pause and its settings (the authorization among them) before every call to a model, and stops before the next one: the call already in flight finishes and is charged, nothing after it is sent, the diary records `run_stopped`, and the next run starts the interrupted review again. Because the diary takes one writer at a time, a revocation made during a run is recorded there by the next run that holds the lock, with the time it was made. Granting consent and changing the profile still wait for the run to end.

For web/desktop integration, keep requested profile and effective applied profile separate. Use a per-account, versioned policy with authenticated owner changes, optimistic concurrency and explicit device acknowledgement; do not silently replace a running device's profile. Show actual effective mode, last application, estimated spend, pause state and explicit authorization status. A hosted runner must never accept arbitrary user-supplied URLs or environment variable names; use vetted provider IDs/endpoints and isolated credential references, with SSRF protection, TLS, tenant isolation, and server-side spend reservation/reconciliation. Keep API keys out of profile JSON, logs, and browser storage. Free provider quotas must be verified externally. Do not label remote inference from a local runner as always-on cloud execution; managed billing remains unavailable until implemented. Keep data residency/storage and inference permissions separate. Do not automatically route sensitive data to another provider or silently enable paid fallback. Test cross-account isolation, revoked access, stale policy, offline devices, quota exhaustion, and zero unauthorized calls.


## Phase 2: choosing the profile on the memory page

The owner chooses the profile at `/memory?view=cognition_profile` (linked from «Motor cognitivo»), signed in with
their password. What the page keeps is a **request**, versioned per account and sealed with the engine's reviews
(`src/infinito3/remote_cognition_profile.py`); the engine's PC only uses it once the owner confirms it there.

- **A policy, not a configuration.** Each role names a provider from a closed catalogue (`ollama`, `anthropic`,
  `openai`, `deepseek`, `gemini`, `openrouter`), a model, its prices and its limits. The page never keeps or sends an
  address, an environment variable's name or a key: a route that carries one is refused. The engine turns each
  provider into its endpoint and key name with its own copy of the catalogue (`cognition/profiles.CATALOG`), then
  validates the result with the same rules as any profile. A test keeps both catalogues equal.
- **One route per role and no fallback** in this phase, so no paid alternative can switch on unseen.
- **Optimistic concurrency.** Each save carries the version its form was made from; a save over a newer version is
  refused (409) and the page shows what is there now.
- **On the PC.** `python -m cognition profile pull` shows what the page asks for; `--apply` uses it, which revokes the
  consent to spend (authorize again with `python -m cognition authorize`); `--decline [--why TEXT]` tells the page it
  is not used here. A request that cannot become a valid profile is declined with its reason.
- **What the PC tells the page** (`cognition_profile_report`), on every tick (also while paused), on authorize,
  deauthorize, pause, resume, apply and decline: the version applied (or none, for a local file or the usual setup),
  mode, payment, frequency, whether it may spend, whether it is paused, and its estimated spending today and this
  month. Never a memory, a key or an address. The page shows it next to the request, and says when the PC has not
  confirmed the latest version. A Windows notification offers each new requested version once.
- **Tools.** `cognition_profile` (read level) returns the request; `cognition_profile_report` (add level) keeps the
  report and answers the requested version. Neither can grant consent or change the PC's configuration.

Not in this phase: fallback routes chosen on the page, a hosted runner, server-side spend reservation, several engine
PCs per account (the last report wins), managed billing. The OpenAI-compatible endpoints of DeepSeek, Gemini and
OpenRouter in the catalogue are their documented ones **[verify on first use]**.
