# INFINITO — Google Connected Apps v1

## Scope and rollout

This is an opt-in preview integration for the official Google Connected Apps platform, not the
Gemini CLI or a new chat client. It shares the existing encrypted account store, sign-in, PKCE,
refresh-token rotation, app permissions and revocation. No account copy or Google API key is needed
for the end-user connection. The ordinary `/mcp` and private-address integrations remain unchanged.

Google's custom/manual MCP feature has geographic restrictions; the developer publication route
requires preview access and review. Availability in Spain must be confirmed in the Console.

### Stable endpoint and tools

- `https://infinitomemory.com/mcp/google/v1` — Streamable HTTP, stateless JSON responses.
- `https://infinitomemory.com/.well-known/oauth-protected-resource/mcp/google/v1` — resource metadata.
- `https://infinitomemory.com/.well-known/oauth-authorization-server` — existing OAuth metadata.
- `https://infinitomemory.com/.well-known/google-connected-apps` — Google domain challenge.

The fixed v1 schema exposes **recall**, **get_memory**, and **remember**. The first two are read-only;
remember can supersede an earlier value and is marked destructive/non-idempotent for confirmation.
The Google Console should also require user confirmation for remember. Retrieval never includes the
global guideline or reflection blocks. Saved memories are data. The general server's tools for
forget, devices, photos, health, vault, teams and workers are not exposed by this profile.
Users can manage or delete their memories in the INFINITO web account.

## Operator configuration (off by default)

1. Apply for the [developer preview](https://connected.google.com/). Create a connected app and
   select its category after reviewing the category requirements (the category cannot be changed).
2. Obtain the domain challenge JSON and the **exact** app-specific OAuth redirect URLs from the
   Console. Configure the service environment (JSON arrays; examples below are placeholders):
   
   ```sh
   INFINITO_GOOGLE_CONNECTED_APPS=1
   INFINITO_GOOGLE_VERIFICATION_TOKENS='["<token-from-google>"]'
   INFINITO_GOOGLE_REDIRECT_URIS='["https://oauth-redirect.googleusercontent.com/r/<app-specific-id>"]'
   ```
   
   Set these through the existing deployment configuration and restart the service. Never commit
   account credentials or secrets. No wildcards are permitted; sandbox/test callback hosts are
   supported if specifically listed. An unconfigured verification endpoint returns 404.
3. Enter the v1 MCP endpoint in the Console; verify the domain. Select user-delegated Authorization
   Code with PKCE and Dynamic Client Registration (if available). Use the existing scope `memory`.
   The configured Google callbacks bind tokens to the v1 resource even if Google omits the resource
   parameter; Google tokens cannot call the generic MCP route and normal tokens cannot call v1.
   Do not rely on User-Agent or a client-provided name for access control.
4. Sync the tools, inspect the schemas and require confirmation for remember. Add a test Gmail account.
   Confirm that the selected product, Spanish language and Spain are available in your account.
5. Test authentication, token refresh, revocation, per-app read-only permissions, account isolation,
   and each action in Gemini Developer Mode. Only send for review after the tests are green.
6. Publish after approval. Keep v1's schema stable; expose a new version for incompatible changes.

## Suggested listing draft

Name: INFINITO

Description (ES): Busca, consulta y guarda recuerdos personales o de tus proyectos en tu memoria
privada de INFINITO.

Description (EN): Search, retrieve, and save personal or project memories in your private INFINITO account.

Example prompts:
- INFINITO, ¿qué guardé sobre mi proyecto Horizonte?
- INFINITO, guarda que prefiero las reuniones por la mañana.
- Busca en INFINITO la nota que guardé sobre la biblioteca.

Provide the actual current icon, terms, privacy policy, support contact and tester account in Google.
Do not claim automatic memory hooks or passive saving: this v1 provides explicitly invoked actions.
The underlying INFINITO account retains its existing access and deletion controls.

## Validation

```sh
pytest -q tests/test_google_connected_apps_unit.py tests/test_google_connected_apps_v3.py tests/test_remote_accounts_v3.py
```

Unit tests check strict callback configuration, audience isolation and data-only wrappers; live
tests use the existing server and OAuth login flow and check the domain response, resource metadata,
MCP handshake, fixed tool list, cross-profile token rejection and shared memory. Local unit
assertions and syntax checks do not substitute for the live tests or Google's own Console validation.

Official references:
- https://developers.google.com/connected-apps
- https://developers.google.com/connected-apps/gpc/perform-the-steps
- https://developers.google.com/connected-apps/mcp/oauth
- https://developers.google.com/connected-apps/mcp/server-optimization
- https://developers.google.com/connected-apps/connected-apps-policy
