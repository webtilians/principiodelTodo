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
