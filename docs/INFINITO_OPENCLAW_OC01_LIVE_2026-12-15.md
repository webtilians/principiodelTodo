# INFINITO × OpenClaw — OC-01 contra un gateway real (15/12/2026)

Acta de la aceptación de OC-01 que pedía el ADR ([§10](INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md)): el puente de
INFINITO contra un gateway oficial de OpenClaw instalado y en marcha, no contra el gateway falso de los tests. Aquí
consta lo ejecutado, lo que salió, los fallos encontrados y corregidos, y lo que sigue sin verificar.

## 1. Entorno

| | |
|---|---|
| Máquina | PC de Enrique, Windows 11 Pro. Se eligió frente al VPS de Hetzner (decisión en la memoria de INFINITO). |
| Node | 24.24.0 portátil (zip oficial). SHA-256 comprobado contra `SHASUMS256.txt` de nodejs.org; la firma GPG no se comprobó. El Node 20 global no se tocó. |
| OpenClaw | `openclaw@2026.12.12` (commit `7ee53db`), instalado con npm y versión exacta. Primero se instaló sin scripts y se revisaron los de instalación. Después se ejecutaron con `npm rebuild`. Son los de `openclaw`, `esbuild` y `protobufjs`; el de `@google/genai` no hace nada. |
| Ubicación | `%USERPROFILE%\.infinito\openclaw\`: `node\`, `app\` (682 MB de `node_modules`), `state\` (`OPENCLAW_STATE_DIR` y `OPENCLAW_CONFIG_PATH`), `logs\`, `snapshots\`. No se usa `~/.openclaw`. |
| Configuración | La de `integrations/openclaw/openclaw.example.json5`, más `gateway.mode: "local"`, `bind: "loopback"` y `port: 18789`. `openclaw config validate` la da por válida. |
| Token | 43 caracteres, generado con `secrets` de Python, en `gateway.token`. La ACL deja leer y escribir solo a la cuenta de Enrique. No se ha mostrado ni registrado, ni se ha guardado en el repositorio o la memoria. Se comprobó que no aparece en los registros del gateway ni en los snapshots. |
| Fuera de alcance | Sin proveedores de modelos, sin canales y sin WhatsApp vinculado. No se instaló daemon ni servicio. |
| Puente | `master` en `6a4f3aa`, más los arreglos de este PR (§4). |

Arranque y parada: `integrations/openclaw/scripts/start-gateway.ps1` y `stop-gateway.ps1`. El primero carga el token
desde el archivo y no lo deja en el entorno de la sesión. El segundo solo para el proceso que arrancó el primero.

## 2. Resultados

| Criterio (dossier §9, ADR §10) | Resultado | Evidencia |
|---|---|---|
| Healthcheck | **Pasa** | `health`: conectado, protocolo 4, servidor `2026.12.12` igual a la versión fijada, 580 métodos anunciados, rol `operator`, scope `operator.read`, `health.ok`. |
| Solo en este PC | **Pasa** | `netstat`: escucha solo en `127.0.0.1:18789`. |
| Autenticación | **Pasa** | Con un token falso, el gateway responde `unauthorized: gateway token mismatch`. |
| Inventario completo | **Pasa** | 873 entradas, 809 verificadas en vivo: 28 canales, 74 comandos, 89 modelos de catálogo, 536 plugins, 58 skills y 88 herramientas. `digest` `230b484bc15da0ce…`. |
| Catálogo frente a vista efectiva | **Pasa** | `tools.effective` de una sesión creada para la prueba: el gateway ofrece 4 herramientas (`agents_list`, `get_goal`, `presence`, `session_status`), excluye 72 y da 2 por no disponibles, cada una con su motivo («minimal profile», «Denied by tools.deny»). La vista no cambia el `status` de INFINITO ni el `digest`: es la misma con sesión y sin ella. |
| Llamada inocua sin LLM | **Pasa** con `agents_list` | `probe`: `POST /tools/invoke` devuelve 200, `ok: true` y `{requester: "main", agents: [{id: "main", configured: true}]}`. También funciona sin sesión. |
| Llamada inocua `session_status` | **Falla dentro de OpenClaw** | 500, `tool_error`. El registro del gateway dice `Bundled plugin dirName must be a single directory:` con el nombre vacío. Parece un fallo de 2026.12.12 en Windows. Es una inferencia: no está confirmado ni comunicado a OpenClaw. |
| Las prohibidas no se ejecutan | **Pasa** | `exec`, `fs_write` y `message` devuelven 404 `Tool not available`. |
| Reinicio | **Pasa** | Dos reinicios, los dos arrancando con `start-gateway.ps1`; el segundo también paró con `stop-gateway.ps1`. `health` sigue bien después. El inventario tras el reinicio tiene el mismo `digest` y `diff` sale vacío (0 añadidas, 0 cambiadas, 0 quitadas). |
| Rollback de versión | **No ejecutado** | El camino está documentado (§6), pero 2026.11.33 no se ha instalado ni probado. |

Ninguna herramienta queda en `available` (0 de 873). `tools.catalog` de 2026.12.12 no da el esquema JSON de ninguna,
así que el puente las marca `unverified`, y el despachador de OC-03 no ejecuta una herramienta sin esquema salvo que
Enrique la apunte en `trust_schemaless`. Es lo previsto en el diseño, no un fallo, pero deja una decisión pendiente (§5).

## 3. Lo que enseñó el gateway real

- **No existe la sesión `main`** mientras no haya una sesión. `tools.effective` con `sessionKey: "main"` responde
  `unknown session key "main"`. Las claves tienen la forma `agent:<agente>:<tipo>:<uuid>`. Se crea una sin ejecutar nada
  (`runStarted: false`, 0 tokens) con el CLI de OpenClaw:
  `openclaw gateway call sessions.create --params '{"agentId":"main","label":"infinito-oc01"}' --json`.
- **Forma real de `tools.effective`:** `{agentId, profile, groups: [{id, tools}], toolAccess: {checked, profiles, tools:
  [{id, status, reasons}]}, notices: [{id, severity, message}]}`. Los avisos vienen por `id`, no por `code`.
- **El inventario crece mientras el gateway termina de arrancar.** A los pocos segundos había 411 entradas, y 873
  cuando terminó de cargar. El arranque completo tarda unos 50 s hasta `http server listening` y unos 60 s hasta
  `ready`. Conviene tomar los snapshots después de `ready`.
- **Carga 18 plugins aunque no haya modelos ni canales:** anthropic, browser, canvas, cua-computer, deep-research,
  device-pair, file-transfer, geolocation, github, google, linux-node, llama-cpp, memory-core, ollama, openai,
  skill-workshop, talk-voice y xai. Con `plugins.allow` vacío no hay restricción. El perfil `minimal` y las denegaciones
  impiden usar sus herramientas, pero el código se carga igualmente.
- **Memoria:** el proceso `node.exe` del gateway ocupaba 1,24 GB (working set de Windows, una sola medida) con esos
  plugins. Refuerza la decisión de no ponerlo en el VPS, donde INFINITO ya tiene un límite de 550 MB.
- **Aviso en cada arranque:** `skills_search`, `skills_read`, `tool_search` y `tool_describe` de la lista `alsoAllow`
  del ejemplo no existen en esta instalación sin modelo ni plugin. No hacen daño.

## 4. Fallos del puente encontrados y corregidos en este PR

| Fallo | Arreglo | Test |
|---|---|---|
| La documentación y el despachador usaban `main` como sesión. El despachador lo tenía fijo y por eso nunca leía la vista efectiva. | Sin valor por defecto: la sesión viene de `--session` o de `INFINITO_OPENCLAW_SESSION`. Si no hay sesión, la vista se omite y se dice por qué. Si el gateway no conoce la clave, una nota explica cómo encontrar una. | `test_an_unknown_session_key_says_how_to_find_one`, `test_the_session_is_the_owners_setting_never_a_guessed_main` |
| No había forma de ver las claves de sesión desde el puente. | Nuevo comando `sessions` (`sessions.list`, solo lectura). Devuelve clave, etiqueta, origen y fecha; nunca rutas ni contenido. | `test_sessions_lists_keys_and_nothing_else_of_them` |
| `probe` usaba `session_status`, que falla en Windows, y salía con 0 aunque la llamada fallara. | `probe` usa `agents_list` por defecto; `--tool session_status` sigue disponible y no admite otras. Sale con 1 si el resultado no es `succeeded`; un 200 sin `ok: true` cuenta como `unknown`. | `test_probe_is_one_harmless_call_and_needs_the_reviewed_version`, `test_a_probe_that_does_not_succeed_fails_the_command` |
| No se leían `toolAccess` ni los avisos por `id`. Además, la vista efectiva añadía la nota «tools.catalog: no JSON schema», que es del catálogo, no de la vista. | `read_access` lee el estado y los motivos del gateway por herramienta (`session_access` en cada entrada). Los avisos se leen por `code` o `id`. La nota ya no se copia. | `test_the_effective_view_reads_both_shapes`, `test_the_session_view_is_the_gateways_own_…` |
| El `digest` cambiaba según la sesión previsualizada. | El `digest` excluye `in_effective_session` y `session_access`: es de la instalación, no de la sesión. | Mismo test: el `digest` es igual con sesión y sin ella. Comprobado también en vivo. |

Suite: con el Python del sistema, 998 pasan, 47 se omiten y 10 se deseleccionan (`test_device_timeline_v3.py`, sin
tzdata en Windows). Se omiten módulos enteros por faltar `cryptography`, `mcp`, `starlette` y `pykeepass`; entre ellos
está el test del servidor MCP con `capabilities_*`. Ese lo cubre la CI del PR, con todas las dependencias.

## 5. Decisiones de Enrique

1. **Herramientas sin esquema:** ninguna llega a `available` sin esquema. Para ejecutar `agents_list`, `get_goal` o
   `presence` desde INFINITO (MCP `capabilities_invoke`), hay que listarlas en `trust_schemaless` de
   `~/.infinito/openclaw/policy.json`. Recomendación: solo `agents_list` por ahora, que es de lectura y está verificada.
2. **Restringir plugins:** poner en `plugins.allow` solo lo necesario (en OC-02, `whatsapp` y `infinito-collector`).
   Bajaría la memoria y la superficie de ataque. Recomendado antes de vincular WhatsApp.
3. **Arranque automático:** el gateway corre ahora solo cuando se lanza `start-gateway.ps1`. Un servicio o una tarea
   programada es otra decisión, sin tomar.
4. Siguen abiertas las de OC-02: cuenta de prueba o real, textos y retención.

## 6. Volver atrás

- **Parar:** `stop-gateway.ps1`. INFINITO no depende del gateway.
- **Revocar:** borrar o regenerar `gateway.token` y arrancar de nuevo.
- **Quitarlo todo:** parar el gateway y borrar `%USERPROFILE%\.infinito\openclaw\node`, `app`, `state`, `logs`,
  `snapshots` y `npm-cache`. No toca nada fuera de esa carpeta. La bandeja de OC-02 (`inbox.sqlite3`), si existe, también
  está ahí.
- **Volver a la versión anterior (no ejecutado):** `npm install --prefix …\app openclaw@2026.11.33 --save-exact`,
  después `INFINITO_OPENCLAW_VERSION=2026.11.33`, y un snapshot y `diff` antes de usarla.
